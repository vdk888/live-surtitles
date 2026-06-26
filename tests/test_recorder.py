"""Recorder tests — server-side audio recording (R1).

What R1 adds:
- New `AudioRecorder` class wrapping Python's stdlib `wave` module.
  Accepts float32 mono PCM samples via `.feed(samples)`, writes to disk
  as 16-bit PCM WAV (lossless, no external dependency). Files are written
  with a `.partial` extension that gets renamed to `.wav` on `.stop()`.
- Configurable: `recording_enabled` (bool), `recording_dir` (path),
  `recording_sample_rate` (Hz). Defaults pulled from CFG / config.json.
- Failure mode: if disk is full or write fails, the recorder silently
  disables itself so the matcher pipeline keeps working. Audio recording
  is NOT load-bearing for the live show.

Why WAV instead of FLAC: The target machine may lack ffmpeg. WAV via
stdlib works on every Python install. Trade-off is ~144 MB/show vs
~85 MB FLAC; per Joris's call it's acceptable for the diagnostic phase.

What MUST NOT change:
- Steps 1-6 helpers untouched
- find_match / tier2_match / try_emergency_rescue untouched
- AppState fields and pipeline wiring (caller decides whether to feed
  audio_callback samples to the recorder)
"""
import os
import sys
import time
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402


@pytest.fixture
def tmp_recording_dir(tmp_path):
    d = tmp_path / "recordings"
    d.mkdir()
    yield d


# ─── 1. AudioRecorder construction + config ──────────────────────────────

class TestRecorderConstruction:

    def test_disabled_when_recording_disabled_flag(self, tmp_recording_dir):
        # Even with stdlib available, recording=False keeps it dormant
        rec = server.AudioRecorder(
            output_dir=tmp_recording_dir,
            sample_rate=16000,
            enabled=False,
        )
        assert rec.is_active is False
        rec.start()  # no-op
        assert rec.is_active is False
        rec.feed(np.zeros(1600, dtype=np.float32))  # no-op
        rec.stop()  # no-op
        # No file should be created
        assert list(tmp_recording_dir.glob("*")) == []

    def test_creates_output_dir_if_missing(self, tmp_path):
        target = tmp_path / "new_recordings"
        assert not target.exists()
        rec = server.AudioRecorder(
            output_dir=target,
            sample_rate=16000,
            enabled=True,
        )
        rec.start()
        assert target.exists()
        rec.stop()


# ─── 2. Filename pattern + lifecycle ──────────────────────────────────────

class TestRecorderLifecycle:

    def test_filename_uses_iso_timestamp(self, tmp_recording_dir):
        rec = server.AudioRecorder(
            output_dir=tmp_recording_dir,
            sample_rate=16000,
            enabled=True,
        )
        rec.start()
        path = rec.partial_path
        assert path is not None
        # Pattern: YYYY-MM-DD_HH-MM-SS_<id>.wav.partial
        # Format chosen at module-import time via AudioRecorder.EXTENSION;
        # changing format only changes the suffix, not the timestamp shape.
        name = path.name
        assert name.endswith(server.AudioRecorder.EXTENSION + ".partial")
        # Date prefix pattern check
        assert name[:4].isdigit()  # year
        assert name[4] == "-"
        rec.stop()

    def test_feed_writes_pcm_frames(self, tmp_recording_dir):
        rec = server.AudioRecorder(
            output_dir=tmp_recording_dir,
            sample_rate=16000,
            enabled=True,
        )
        rec.start()
        # Feed 1 second of audio (16000 samples)
        samples = np.random.uniform(-0.5, 0.5, 16000).astype(np.float32)
        rec.feed(samples)
        rec.stop()
        # The final WAV should exist and contain the right number of frames
        assert rec.final_path.exists()
        with wave.open(str(rec.final_path), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2  # 16-bit
            assert wf.getframerate() == 16000
            assert wf.getnframes() == 16000

    def test_feed_clamps_out_of_range(self, tmp_recording_dir):
        # Floats outside [-1, 1] should be clipped, not overflow
        rec = server.AudioRecorder(
            output_dir=tmp_recording_dir,
            sample_rate=16000,
            enabled=True,
        )
        rec.start()
        # Mix of in-range and out-of-range samples
        samples = np.array([0.5, 1.5, -2.0, 0.0, 0.99], dtype=np.float32)
        rec.feed(samples)
        rec.stop()
        with wave.open(str(rec.final_path), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            int16 = np.frombuffer(frames, dtype=np.int16)
        # 1.5 should clip to 32767, -2.0 to -32768
        assert int16[0] == int(0.5 * 32767)
        assert int16[1] == 32767  # clipped
        assert int16[2] == -32767  # clipped (-1.0 * 32767)
        assert int16[3] == 0
        assert int16[4] == int(0.99 * 32767)

    def test_stop_renames_partial_to_final(self, tmp_recording_dir):
        rec = server.AudioRecorder(
            output_dir=tmp_recording_dir,
            sample_rate=16000,
            enabled=True,
        )
        rec.start()
        partial_path = rec.partial_path
        rec.feed(np.zeros(1600, dtype=np.float32))
        rec.stop()
        # Partial should be renamed
        final_path = partial_path.with_suffix("")  # strips .partial → .wav
        assert final_path.exists()
        assert not partial_path.exists()

    def test_stop_idempotent(self, tmp_recording_dir):
        rec = server.AudioRecorder(
            output_dir=tmp_recording_dir,
            sample_rate=16000,
            enabled=True,
        )
        rec.start()
        rec.stop()
        # Second stop must not crash
        rec.stop()

    def test_feed_after_stop_is_noop(self, tmp_recording_dir):
        rec = server.AudioRecorder(
            output_dir=tmp_recording_dir,
            sample_rate=16000,
            enabled=True,
        )
        rec.start()
        rec.feed(np.zeros(1600, dtype=np.float32))
        rec.stop()
        # Feed after stop must not crash
        rec.feed(np.ones(1600, dtype=np.float32))
        # Final file should only contain the pre-stop frames
        with wave.open(str(rec.final_path), "rb") as wf:
            assert wf.getnframes() == 1600

    def test_double_start_is_noop(self, tmp_recording_dir):
        rec = server.AudioRecorder(
            output_dir=tmp_recording_dir,
            sample_rate=16000,
            enabled=True,
        )
        rec.start()
        first_partial = rec.partial_path
        rec.start()
        # Second start should not change the path (it's idempotent)
        assert rec.partial_path == first_partial
        rec.stop()


# ─── 3. Crash resilience — feed errors don't kill the matcher ────────────

class TestRecorderResilience:

    def test_feed_swallows_write_errors(self, tmp_recording_dir, monkeypatch):
        """If the wave file's writeframes raises mid-show, the recorder
        must not propagate the exception — the matcher pipeline calls
        feed() on every audio chunk and a crashed recorder must not
        poison it."""
        rec = server.AudioRecorder(
            output_dir=tmp_recording_dir,
            sample_rate=16000,
            enabled=True,
        )
        rec.start()
        # Replace writeframes with a function that raises
        def broken(_): raise OSError("disk full")
        rec._wav.writeframes = broken
        # Should not raise
        rec.feed(np.zeros(1600, dtype=np.float32))
        # Should self-disable so further feeds don't keep trying
        assert rec.is_active is False
        rec.stop()  # graceful even after self-disable


# ─── 4. Retention GC — delete old recordings ─────────────────────────────

class TestRetentionGC:

    def test_deletes_files_older_than_retention(self, tmp_recording_dir):
        old_file = tmp_recording_dir / "2026-04-01_19-00_old.wav"
        recent_file = tmp_recording_dir / "2026-05-04_19-00_recent.wav"
        old_file.write_bytes(b"old")
        recent_file.write_bytes(b"recent")

        # Set mtime to 30 days ago for old, 1 day ago for recent
        now = time.time()
        os.utime(old_file, (now - 30 * 86400, now - 30 * 86400))
        os.utime(recent_file, (now - 1 * 86400, now - 1 * 86400))

        deleted = server.gc_old_recordings(tmp_recording_dir, retention_days=14)

        assert old_file in deleted or str(old_file) in deleted or \
               not old_file.exists()
        assert recent_file.exists()

    def test_handles_empty_dir(self, tmp_recording_dir):
        deleted = server.gc_old_recordings(tmp_recording_dir, retention_days=14)
        assert deleted == [] or len(deleted) == 0

    def test_handles_missing_dir(self, tmp_path):
        missing = tmp_path / "nonexistent"
        deleted = server.gc_old_recordings(missing, retention_days=14)
        assert deleted == [] or len(deleted) == 0

    def test_only_deletes_recording_files(self, tmp_recording_dir):
        # GC should not touch unrelated files (e.g., pace_table.json, logs)
        wav_old = tmp_recording_dir / "2026-04-01_19-00_old.wav"
        wav_partial_old = tmp_recording_dir / "2026-04-01_19-00_old.wav.partial"
        flac_legacy_old = tmp_recording_dir / "2026-04-01_19-00_legacy.flac"
        opus_legacy_old = tmp_recording_dir / "2026-04-01_19-00_legacy.opus"
        unrelated = tmp_recording_dir / "README.txt"
        for f in (wav_old, wav_partial_old, flac_legacy_old, opus_legacy_old, unrelated):
            f.write_bytes(b"x")
            os.utime(f, (time.time() - 30 * 86400, time.time() - 30 * 86400))

        server.gc_old_recordings(tmp_recording_dir, retention_days=14)
        assert not wav_old.exists()
        assert not wav_partial_old.exists()
        assert not flac_legacy_old.exists()  # legacy format also collected
        assert not opus_legacy_old.exists()  # legacy format also collected
        assert unrelated.exists()  # untouched
