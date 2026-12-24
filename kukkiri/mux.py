
from __future__ import annotations

import io
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from fractions import Fraction
from pathlib import Path

SEGMENT_S = 4
HLS_TIME = 0.5
FRAGMENT_S = 2
MATRICES = {"bt709": 1, "bt601": 6}
logger = logging.getLogger(__name__)


def exact_frame_times(fps: float) -> tuple[str, list[str]]:
    r = Fraction(fps).limit_denominator(1001)
    setts = f"setts=ts=N*{r.denominator}/({r.numerator}*TB)"
    if sys.platform == "darwin":
        setts += f":duration={r.denominator}/({r.numerator}*TB)"
    return f"{r.numerator}/{r.denominator}", ["-bsf:v", setts]


def fragment_idr_period(fps: float) -> int | None:
    return max(1, round(FRAGMENT_S * fps)) if os.environ.get("KUKKIRI_WATCHABLE") == "1" else None


def settings_text(meta: dict) -> str:
    parts = [str(meta.get("model") or "kukkiri")]
    if meta.get("lora"):
        parts[0] += f", own LoRA {meta['lora']}" + (f" ({meta['lora_hash']})" if meta.get("lora_hash") else "")
    if meta.get("detector"):
        parts[0] += ", own detector" if meta["detector"] == "own" else f", detector {meta['detector']}"
    if meta.get("detector_file"):
        parts[0] += f" {meta['detector_file']}" + (f" ({meta['detector_hash']})" if meta.get("detector_hash") else "")
    if meta.get("ltx_strength") is not None:
        parts.append(f"strength {meta['ltx_strength']:g}")
    if meta.get("sensitivity"):
        parts.append(f"sensitivity {meta['sensitivity']}")
    if meta.get("ltx_min_size") is not None:
        parts.append(f"min area {100 * meta['ltx_min_size']:g}%")
    if meta.get("upscale"):
        parts.append(f"upscaled {meta['upscale']}x with RelayVSR")
    return ", ".join(parts)


def output_comment(meta: dict) -> str:
    return f"restored with kukkiri {meta.get('kukkiri') or '?'}, {settings_text(meta)}"


MOOV_MAX_BYTES = 512 << 20


def _boxes(data: bytes, start: int = 0, end: int | None = None):
    import struct

    end = len(data) if end is None else end
    while start + 8 <= end:
        size, kind = struct.unpack_from(">I4s", data, start)
        head = 8
        if size == 1 and start + 16 <= end:
            size, head = struct.unpack_from(">Q", data, start + 8)[0], 16
        elif size == 0:
            size = end - start
        if size < head or start + size > end:
            return
        yield kind, start + head, start + size
        start += size


def _read_moov(path: Path) -> bytes | None:
    import struct

    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        total, at = f.tell(), 0
        while at + 8 <= total:
            f.seek(at)
            head = f.read(16)
            size, kind = struct.unpack_from(">I4s", head)
            skip = 8
            if size == 1 and len(head) == 16:
                size, skip = struct.unpack_from(">Q", head, 8)[0], 16
            elif size == 0:
                size = total - at
            if size < skip:
                return None
            if kind == b"moov":
                if size - skip > MOOV_MAX_BYTES:
                    return None
                f.seek(at + skip)
                return f.read(size - skip)
            at += size
    return None


def _wrapped_edit(moov: bytes, trak: tuple[int, int], movie_scale: int) -> tuple[float, float] | None:
    import struct

    def children(span):
        return {k: (x, y) for k, x, y in _boxes(moov, *span)}

    box = children(trak)
    mdia = children(box[b"mdia"])
    hdlr = mdia[b"hdlr"]
    if hdlr[1] - hdlr[0] < 12 or moov[hdlr[0] + 8 : hdlr[0] + 12] != b"soun" or b"edts" not in box:
        return None
    ea, eb = children(box[b"edts"])[b"elst"]
    count = struct.unpack_from(">I", moov, ea + 4)[0] if eb - ea >= 8 else 0
    if moov[ea] != 0 or count not in (1, 2) or 8 + 12 * count > eb - ea:
        return None
    edits = list(struct.iter_unpack(">Ii4x", moov[ea + 8 : ea + 8 + 12 * count]))
    delay = 0
    if count == 2:
        if edits[0][1] != -1:
            return None
        delay, edits = edits[0][0], edits[1:]
    stored, media_start = edits[0]
    ma, mb = mdia[b"mdhd"]
    at = ma + (20 if moov[ma] == 1 else 12)
    if media_start < 0 or at + 4 > mb:
        return None
    media_scale = struct.unpack_from(">I", moov, at)[0]
    samples, longest = _sample_ticks(moov, mdia)
    if not media_scale or not stored or not samples:
        return None
    true = (samples - media_start) * movie_scale / media_scale
    wraps = round((true - stored) / 2**32)
    if wraps < 1 or abs(stored + wraps * 2**32 - true) > 2 * longest * movie_scale / media_scale:
        return None
    return delay / movie_scale - media_start / media_scale, true / movie_scale


def _sample_ticks(moov: bytes, mdia: dict) -> tuple[int, int]:
    import struct

    stbl = {k: (x, y) for k, x, y in _boxes(moov, *{k: (x, y) for k, x, y in _boxes(moov, *mdia[b"minf"])}[b"stbl"])}
    ta, tb = stbl[b"stts"]
    n = struct.unpack_from(">I", moov, ta + 4)[0] if tb - ta >= 8 else 0
    if not n or 8 + 8 * n > tb - ta:
        return 0, 0
    total = longest = 0
    for c, d in struct.iter_unpack(">II", memoryview(moov)[ta + 8 : ta + 8 + 8 * n]):
        total += c * d
        longest = max(longest, d)
    return total, longest


def _media_seconds(moov: bytes, mdia: dict) -> float:
    import struct

    ma, mb = mdia[b"mdhd"]
    scale = struct.unpack_from(">I", moov, ma + (20 if moov[ma] == 1 else 12))[0]
    return _sample_ticks(moov, mdia)[0] / scale


def audio_edit_list_wrapped(path: Path) -> float | None:
    import struct

    try:
        moov = _read_moov(Path(path))
        if not moov:
            return None
        movie_scale, sound, video = None, [], []
        for kind, a, b in _boxes(moov):
            if kind == b"mvhd" and b - a >= 24:
                movie_scale = struct.unpack_from(">I", moov, a + (20 if moov[a] == 1 else 12))[0]
            elif kind == b"trak":
                span = {k: (x, y) for k, x, y in _boxes(moov, a, b)}.get(b"mdia")
                mdia = {k: (x, y) for k, x, y in _boxes(moov, *span)} if span else {}
                hdlr = mdia.get(b"hdlr")
                kind = moov[hdlr[0] + 8 : hdlr[0] + 12] if hdlr else b""
                if kind == b"soun":
                    sound.append((a, b))
                elif kind == b"vide":
                    video.append(_media_seconds(moov, mdia))
        if not movie_scale or not sound:
            return None
        wrapped = [_wrapped_edit(moov, t, movie_scale) for t in sound]
        if len(sound) > 1:
            if any(w is not None for w in wrapped):
                logger.warning(f"{Path(path).name}: an audio track's edit list is shorter than its audio (a 32-bit "
                               "overflow); with several audio tracks it is kept as it is")
            return None
        if wrapped[0] is None or not video or abs(wrapped[0][1] - video[0]) > 1:
            return None
        return wrapped[0][0]
    except Exception:
        return None


def partial_path(dst: Path) -> Path:
    return Path(dst).with_name(Path(dst).name + ".part")


def _unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as e:
        logger.warning(f"could not remove {path.name}: {e}")


class _PipeReader(io.RawIOBase):

    def __init__(self, fd: int):
        self._f = os.fdopen(fd, "rb", buffering=0)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def readinto(self, b) -> int:
        return self._f.readinto(b)

    def close(self) -> None:
        self._f.close()
        super().close()


LIVE_FILES = ("index.m3u8", "init.mp4", "seg_*.m4s", "index.m3u8.tmp", "init.mp4.tmp", "seg_*.m4s.tmp", "upload/index.m3u8")


def clear_live(live_dir: Path) -> None:
    live_dir.mkdir(parents=True, exist_ok=True)
    for pattern in LIVE_FILES:
        for path in live_dir.glob(pattern):
            _unlink(path)


def _close_unfinished(container, live_dir: Path) -> None:
    playlist = live_dir / "index.m3u8"
    before = playlist.read_text() if playlist.exists() else ""
    container.close()
    if before:
        tmp = playlist.with_name("index.m3u8.tmp")
        tmp.write_text(before)
        for _ in range(20):
            try:
                tmp.replace(playlist)
                break
            except PermissionError:
                time.sleep(0.1)
        else:
            playlist.write_text(before)
            _unlink(tmp)
    else:
        _unlink(playlist)
    listed = set(before.splitlines())
    for seg in live_dir.glob("seg_*.m4s"):
        if seg.name not in listed:
            _unlink(seg)


def _copy(pkt):
    import av

    c = av.Packet(bytes(pkt))
    c.pts, c.dts, c.duration, c.time_base, c.is_keyframe = pkt.pts, pkt.dts, pkt.duration, pkt.time_base, pkt.is_keyframe
    return c


class GrowingMp4:

    def __init__(self, src: Path, out: Path, fps: float, duration_s: float, codec: str = "h264",
                 live_dir: Path | None = None, sar: tuple[int, int] | None = None):
        self.live_dir, self.sar = live_dir, sar
        rfd, wfd = os.pipe()
        self.stdin = os.fdopen(wfd, "wb")
        self.frames = 0
        self.error: BaseException | None = None
        self._stopping = self._resumable = False
        self._read = _PipeReader(rfd)
        self._thread = threading.Thread(target=self._run, args=(Path(src), Path(out), fps, duration_s, codec), daemon=True)
        self._thread.start()

    def _run(self, src: Path, out_path: Path, fps: float, duration_s: float, codec: str) -> None:
        files: list = []
        try:
            import av

            r = Fraction(fps).limit_denominator(1001)
            tb = 1 / r
            vin = av.open(self._read, format=codec, options={"framerate": f"{r.numerator}/{r.denominator}"})
            files.append(vin)
            out = av.open(str(out_path), "w", format="mp4",
                          options={"movflags": "delay_moov+default_base_moof+frag_keyframe", "frag_duration": str(FRAGMENT_S * 1000000)})
            files.append(out)
            moved = audio_edit_list_wrapped(src)
            whole = {"options": {"ignore_editlist": "1"}} if moved is not None else {}
            try:
                ain = av.open(str(src), metadata_errors="replace", **whole)
            except TypeError:
                ain = av.open(str(src), **whole)
            files.append(ain)

            def streams(o) -> tuple:
                vs = o.add_stream_from_template(vin.streams.video[0])
                vs.time_base = tb
                if codec == "hevc":
                    vs.codec_tag = "hvc1"
                if self.sar and o is not out:
                    vs.sample_aspect_ratio = Fraction(*self.sar)
                return o, vs, {s.index: o.add_stream_from_template(s) for s in ain.streams.audio}

            live: list = []

            def live_stopped(e: BaseException) -> None:
                logger.warning(f"the live stream stopped: {e!r}; the restore goes on")
                try:
                    live.pop()[0].close()
                except Exception:
                    pass

            if self.live_dir:
                try:
                    live.append(streams(av.open((self.live_dir / "index.m3u8").as_posix(), "w", format="hls", options={
                        "hls_time": str(HLS_TIME), "hls_playlist_type": "event", "hls_list_size": "0",
                        "hls_segment_type": "fmp4", "hls_fmp4_init_filename": "init.mp4",
                        "hls_segment_filename": (self.live_dir / "seg_%05d.m4s").as_posix(),
                        "hls_flags": "temp_file+independent_segments"})))
                except Exception as e:
                    logger.warning(f"the live stream stopped: {e!r}; the restore goes on")
            _, vs, audio = streams(out)

            def mux(pkt, source: int | None = None) -> None:
                if live:
                    try:
                        one = _copy(pkt)
                        one.stream = live[0][1] if source is None else live[0][2][source]
                        live[0][0].mux(one)
                    except Exception as e:
                        live_stopped(e)
                pkt.stream = vs if source is None else audio[source]
                out.mux(pkt)

            start = (ain.start_time or 0) / 1e6
            start -= moved or 0
            packets = ain.demux(*ain.streams.audio) if audio else iter(())
            pending = next(packets, None)

            last_dts: dict[int, int] = {}

            def audio_until(t: float) -> None:
                nonlocal pending
                while pending is not None:
                    if pending.pts is None or pending.size == 0:
                        pending = next(packets, None)
                        continue
                    at = float(pending.pts * pending.time_base) - start
                    if at >= min(t, duration_s):
                        return
                    if at < 0:
                        pending = next(packets, None)
                        continue
                    shift = round(start / pending.time_base)
                    pending.pts -= shift
                    if pending.dts is not None:
                        pending.dts -= shift
                        prev = last_dts.get(pending.stream.index)
                        if prev is not None and pending.dts <= prev:
                            step = prev + 1 - pending.dts
                            pending.dts += step
                            pending.pts += step
                        last_dts[pending.stream.index] = pending.dts
                    mux(pending, pending.stream.index)
                    pending = next(packets, None)

            for pkt in vin.demux(vin.streams.video[0]):
                if pkt.size == 0:
                    continue
                pkt.time_base = tb
                pkt.pts = pkt.dts = self.frames
                pkt.duration = 1
                mux(pkt)
                self.frames += 1
                audio_until(float(self.frames * tb))
            if not self._stopping:
                audio_until(duration_s)
            if live:
                try:
                    if self._resumable:
                        _close_unfinished(live[0][0], self.live_dir)
                    else:
                        live[0][0].close()
                except Exception as e:
                    live_stopped(e)
            out.close()
            vin.close()
            ain.close()
        except BaseException as e:
            self.error = e
            for f in files:
                try:
                    f.close()
                except Exception:
                    pass
        finally:
            self._read.close()

    def close(self, stopping: bool = False, resumable: bool = False) -> None:
        self._stopping, self._resumable = stopping, resumable
        try:
            self.stdin.close()
        except OSError:
            pass
        self._thread.join()


class PipedMp4:

    def __init__(self, out: Path, fps: float, codec: str = "h264", ffmpeg: str = "ffmpeg"):
        rate, stamp = exact_frame_times(fps)
        self.error: BaseException | None = None
        self._err = tempfile.TemporaryFile()
        self._p = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", codec, "-r", rate, "-i", "-", "-c", "copy",
                                    *stamp, "-f", "mp4", str(out)], stdin=subprocess.PIPE, stderr=self._err)
        self.stdin = self._p.stdin

    def close(self, stopping: bool = False, resumable: bool = False) -> None:
        try:
            self.stdin.close()
        except OSError:
            pass
        if stopping:
            self._p.kill()
        if self._p.wait() != 0 and not stopping and self.error is None:
            self._err.seek(0)
            self.error = RuntimeError(self._err.read().decode(errors="replace")[-1000:].strip())


def _has_av() -> bool:
    try:
        import av
    except ImportError:
        return False
    return True


def _has_video(path: Path) -> bool | None:
    from kukkiri.errors import NoVideoTrack
    from kukkiri.video_io import probe

    try:
        return bool(probe(path))
    except NoVideoTrack:
        return False
    except Exception:
        return None


class LiveMuxer:
    def __init__(
        self,
        src: Path,
        dst: Path,
        fps: float,
        duration_s: float,
        live_dir: Path | None = None,
        ffmpeg: str = "ffmpeg",
        sar: tuple[int, int] | None = None,
        size: tuple[int, int] = (0, 0),
        rotation: float = 0,
        codec: str = "h264",
        subtitles: Path | None = None,
        comment: str | None = None,
        matrix: str | None = None,
    ):
        self.src, self.dst, self.live_dir = Path(src), Path(dst), Path(live_dir) if live_dir else None
        self.subtitles = Path(subtitles) if subtitles else None
        self.ffmpeg, self.rotation = ffmpeg, rotation
        self._seen: set[Path] = set()
        self._playlist_dirty = False
        self.dst.parent.mkdir(parents=True, exist_ok=True)
        if sar:
            n, d = sar
            dar = Fraction(size[0] * n, size[1] * d)
            aspect = f"{dar.numerator}:{dar.denominator}"
        self.cut = ["-t", f"{duration_s:.3f}"]
        self.video_only = partial_path(self.dst)
        marks = [f"sample_aspect_ratio={sar[0]}/{sar[1]}"] if sar else []
        if matrix:
            marks += [f"matrix_coefficients={MATRICES[matrix]}", "video_full_range_flag=0"]
        self.final = ["-bsf:v", f"{codec}_metadata={':'.join(marks)}"] if marks else []
        if sar:
            self.final += ["-aspect", aspect]
        if codec == "hevc":
            self.final += ["-tag:v", "hvc1"]
        if comment:
            self.final += ["-metadata", f"comment={comment}"]
        live = self.live_dir
        if live:
            try:
                clear_live(live)
            except OSError as e:
                logger.warning(f"the live stream stopped: {e!r}; the restore goes on")
                live = None
        if live or _has_av():
            self.growing = GrowingMp4(self.src, self.video_only, fps, duration_s, codec, live, sar)
        else:
            self.growing = PipedMp4(self.video_only, fps, codec, ffmpeg)
        self.stdin = self.growing.stdin

    @staticmethod
    def idr_period(fps: float) -> int:
        return max(1, round(SEGMENT_S * fps))

    @property
    def playlist(self) -> Path:
        assert self.live_dir is not None
        return self.live_dir / "index.m3u8"

    def new_files(self) -> list[Path]:
        if not self.live_dir:
            return []
        out: list[Path] = []
        init = self.live_dir / "init.mp4"
        segs = sorted(p for p in self.live_dir.glob("seg_*.m4s") if p not in self._seen)
        if init not in self._seen:
            if not (segs and init.exists() and init.stat().st_size > 0):
                return []
            self._seen.add(init)
            out.append(init)
        for p in segs:
            self._seen.add(p)
            out.append(p)
        if (segs or self._playlist_dirty) and self.playlist.exists():
            out.append(self._playlist_snapshot())
            self._playlist_dirty = False
        return out

    def _playlist_snapshot(self) -> Path:
        lines = self.playlist.read_text().splitlines()
        kept: list[str] = []
        for line in lines:
            if line.startswith("seg_") and self.live_dir / line not in self._seen:
                if kept and kept[-1].startswith("#EXTINF:"):
                    kept.pop()
                continue
            kept.append(line)
        snap = self.live_dir / "upload" / self.playlist.name
        snap.parent.mkdir(exist_ok=True)
        snap.write_text("\n".join(kept) + "\n")
        return snap

    def close(self) -> None:
        self._finish()
        self._playlist_dirty = True

    def _finish(self) -> None:
        self.growing.close()
        if self.growing.error:
            _unlink(self.video_only)
            raise RuntimeError(f"mux failed: {self.growing.error!r}") from self.growing.error
        cmd = [self.ffmpeg, "-y", "-loglevel", "error", "-hide_banner", "-nostdin"]
        rotate = ["-display_rotation", f"{self.rotation:g}"] if self.rotation else []

        from kukkiri.errors import FFmpegError
        from kukkiri.video_io import subtitles_outlast

        moved = audio_edit_list_wrapped(self.src)
        whole = [] if moved is None else ["-ignore_editlist", "1"] + (["-itsoffset", f"{moved:.6f}"] if moved else [])
        if whole:
            logger.warning(f"{self.src.name}: its audio's edit list is shorter than the audio (a 32-bit overflow); "
                           "the audio is copied whole")

        def mux(subtitles: tuple[list[str], list[str]]):
            rest = ["-i", str(self.video_only), *self.cut, *whole, "-i", str(self.src), *subtitles[0], "-map", "0:v:0", "-map",
                    "1:a?", "-c", "copy", *subtitles[1], *self.final, "-movflags", "+faststart", str(self.dst)]
            r = subprocess.run(cmd + rotate + rest, capture_output=True)
            if r.returncode != 0 and b"display_rotation" in r.stderr:
                logger.warning(f"could not keep the video's {self.rotation:g} degree rotation: {r.stderr[-300:]!r}")
                r = subprocess.run(cmd + rest, capture_output=True)
            return r

        subtitles, r = ([], []), None
        try:
            subtitles = self._subtitle_args()
            r = mux(subtitles)
            why = repr(r.stderr[-300:])
            if r.returncode == 0 and subtitles[1] and subtitles_outlast(self.dst, self._length()):
                r, why = None, "a subtitle runs past the end of the video"
        except (OSError, FFmpegError, ValueError, LookupError) as e:
            if not self.subtitles:
                raise
            why = str(e)
        if r is None or (r.returncode != 0 and subtitles[1]):
            logger.warning(f"could not keep the subtitles; the video is written without them: {why}")
            r = mux(([], []))
        failed = f"ffmpeg mux failed ({r.returncode})" if r.returncode != 0 else None
        if failed is None and _has_video(self.dst) is False and _has_video(self.video_only):
            failed = f"{self.dst.name} has no video track"
            _unlink(self.dst)
        if failed:
            kept = self.dst.with_name(self.dst.stem + ".unfinished.mp4")
            try:
                self.video_only.replace(kept)
            except OSError:
                kept = self.video_only
            raise RuntimeError(f"{failed}; the restored video is kept as {kept}: "
                               f"{r.stderr.decode(errors='replace')[-2000:]}")
        if os.environ.get("KUKKIRI_KEEP_PART") != "1":
            _unlink(self.video_only)

    def _length(self) -> float:
        from kukkiri.video_io import probe

        return probe(self.video_only)["video_duration"] or float(self.cut[1])

    def _subtitle_args(self) -> tuple[list[str], list[str]]:
        if not self.subtitles:
            return [], []
        from kukkiri.video_io import subtitle_codecs, subtitle_end, subtitle_options

        codecs = subtitle_codecs(self.subtitles)
        own = self.subtitles.resolve() == self.src.resolve()
        opts = subtitle_options(codecs, self.dst, 1 if own else 2)[0]
        if not opts:
            return [], []
        return [] if own else [*self.cut, "-i", str(self.subtitles)], opts + subtitle_end(self.ffmpeg, self._length())

    def failure(self) -> str | None:
        return f"mux failed: {self.growing.error!r}" if self.growing.error else None

    def kill(self, resumable: bool = False) -> None:
        self.growing.close(stopping=True, resumable=resumable)
        _unlink(self.video_only)
