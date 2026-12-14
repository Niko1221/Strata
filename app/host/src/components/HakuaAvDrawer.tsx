import { useCallback, useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Btn, IconBtn } from './ui';
import { tr } from '../lib/i18n';

interface AvDeviceOption {
  deviceId: string;
  label: string;
}

interface HakuaAvDrawerProps {
  draft: string;
  onDraft: (text: string) => void;
  disabled: boolean;
}

const STORAGE_KEY = 'hakua.av.enabled';

function isUrlUnlocked(): boolean {
  if (typeof window === 'undefined') return false;
  try {
    const params = new URLSearchParams(window.location.search);
    if (params.get('hakua_av') === '1') {
      window.localStorage.setItem(STORAGE_KEY, '1');
      return true;
    }
    return window.localStorage.getItem(STORAGE_KEY) === '1';
  } catch {
    return false;
  }
}

export function HakuaAvDrawer({ draft, onDraft, disabled }: HakuaAvDrawerProps) {
  const [open, setOpen] = useState<boolean>(() => isUrlUnlocked());
  const [cameras, setCameras] = useState<AvDeviceOption[]>([]);
  const [mics, setMics] = useState<AvDeviceOption[]>([]);
  const [selectedCamera, setSelectedCamera] = useState<string>('');
  const [selectedMic, setSelectedMic] = useState<string>('');

  const [cameraActive, setCameraActive] = useState<boolean>(false);
  const [micActive, setMicActive] = useState<boolean>(false);
  const [recordingClip, setRecordingClip] = useState<boolean>(false);
  const [micLevel, setMicLevel] = useState<number>(0);
  const [clipUrl, setClipUrl] = useState<string>('');
  const [status, setStatus] = useState<string>('');
  const [error, setError] = useState<string>('');

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const camStreamRef = useRef<MediaStream | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const rafRef = useRef<number | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const clipChunksRef = useRef<Blob[]>([]);
  const latestDraftRef = useRef<{ draft: string; onDraft: (text: string) => void }>({ draft, onDraft });
  latestDraftRef.current = { draft, onDraft };

  const refreshDevices = useCallback(async () => {
    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.enumerateDevices) return;
    try {
      const list = await navigator.mediaDevices.enumerateDevices();
      const cams: AvDeviceOption[] = list
        .filter((d): d is MediaDeviceInfo => d.kind === 'videoinput')
        .map((d, idx) => ({ deviceId: d.deviceId, label: d.label || `Camera ${idx + 1}` }));
      const audioIns: AvDeviceOption[] = list
        .filter((d): d is MediaDeviceInfo => d.kind === 'audioinput')
        .map((d, idx) => ({ deviceId: d.deviceId, label: d.label || `Microphone ${idx + 1}` }));
      setCameras(cams);
      setMics(audioIns);
      if (cams.length > 0 && !selectedCamera) setSelectedCamera(cams[0].deviceId);
      if (audioIns.length > 0 && !selectedMic) setSelectedMic(audioIns[0].deviceId);
    } catch {
      // Device labels populate after permission grant.
    }
  }, [selectedCamera, selectedMic]);

  const stopCamera = useCallback(() => {
    if (camStreamRef.current) {
      for (const track of camStreamRef.current.getTracks()) track.stop();
      camStreamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
  }, []);

  const stopMic = useCallback(() => {
    if (rafRef.current !== null) {
      window.cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (recorderRef.current && recorderRef.current.state !== 'inactive') {
      try {
        recorderRef.current.stop();
      } catch {
        // Ignore stop race.
      }
    }
    recorderRef.current = null;
    setRecordingClip(false);
    if (audioCtxRef.current) {
      void audioCtxRef.current.close();
      audioCtxRef.current = null;
    }
    if (micStreamRef.current) {
      for (const track of micStreamRef.current.getTracks()) track.stop();
      micStreamRef.current = null;
    }
    setMicActive(false);
    setMicLevel(0);
  }, []);

  const stopAll = useCallback(() => {
    stopCamera();
    stopMic();
  }, [stopCamera, stopMic]);

  const closeDrawer = useCallback(() => {
    stopAll();
    setOpen(false);
  }, [stopAll]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (!e.defaultPrevented && (e.ctrlKey || e.metaKey) && e.shiftKey && !e.altKey && e.key.toLowerCase() === 'm') {
        e.preventDefault();
        setOpen((prev) => {
          if (prev) stopAll();
          return !prev;
        });
      } else if (e.key === 'Escape' && open) {
        e.preventDefault();
        closeDrawer();
      }
    };
    const onToggleEvent = () => {
      setOpen((prev) => {
        if (prev) stopAll();
        return !prev;
      });
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('hakua:toggle-av', onToggleEvent);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('hakua:toggle-av', onToggleEvent);
    };
  }, [open, stopAll, closeDrawer]);

  useEffect(() => {
    if (open) void refreshDevices();
  }, [open, refreshDevices]);

  useEffect(() => {
    return () => {
      stopAll();
      if (clipUrl) URL.revokeObjectURL(clipUrl);
    };
  }, [stopAll, clipUrl]);

  async function startCamera(): Promise<void> {
    setError('');
    setStatus('');
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Camera API is unavailable in this environment.');
      return;
    }
    stopCamera();
    try {
      const constraints: MediaStreamConstraints = {
        video: selectedCamera
          ? { deviceId: { exact: selectedCamera }, width: { ideal: 1280 }, height: { ideal: 720 } }
          : { width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      };
      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      camStreamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCameraActive(true);
      setStatus('Camera live. Click Capture to attach a snapshot to chat.');
      void refreshDevices();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setError(`Camera permission or device error: ${msg}`);
    }
  }

  function captureSnapshotToChat(): void {
    setError('');
    const video = videoRef.current;
    if (!video || !cameraActive || video.videoWidth === 0 || video.videoHeight === 0) {
      setError('Start the camera first before capturing a snapshot.');
      return;
    }
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      setError('Could not create canvas context for snapshot.');
      return;
    }
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => {
      if (!blob) {
        setError('Snapshot encoding failed.');
        return;
      }
      const ts = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
      const file = new File([blob], `hakua-camera-${ts}.png`, { type: 'image/png' });
      window.dispatchEvent(new CustomEvent<File[]>('strata:drop-files', { detail: [file] }));
      setStatus(`Attached ${file.name} (${Math.round(blob.size / 1024)} KiB) to chat.`);
    }, 'image/png');
  }

  async function startMic(): Promise<void> {
    setError('');
    setStatus('');
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Microphone API is unavailable in this environment.');
      return;
    }
    stopMic();
    try {
      const constraints: MediaStreamConstraints = {
        video: false,
        audio: selectedMic
          ? { deviceId: { exact: selectedMic }, echoCancellation: true, noiseSuppression: true }
          : { echoCancellation: true, noiseSuppression: true },
      };
      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      micStreamRef.current = stream;
      const AudioCtx = window.AudioContext;
      const ctx = new AudioCtx();
      audioCtxRef.current = ctx;
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 512;
      source.connect(analyser);
      const data = new Uint8Array(analyser.fftSize);
      const tick = () => {
        analyser.getByteTimeDomainData(data);
        let sumSq = 0;
        for (let i = 0; i < data.length; i += 1) {
          const norm = (data[i] - 128) / 128;
          sumSq += norm * norm;
        }
        const rms = Math.sqrt(sumSq / data.length);
        setMicLevel(Math.min(100, Math.round(rms * 280)));
        rafRef.current = window.requestAnimationFrame(tick);
      };
      rafRef.current = window.requestAnimationFrame(tick);
      setMicActive(true);
      setStatus('Microphone live. Use Dictation or Record Clip.');
      void refreshDevices();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setError(`Microphone permission or device error: ${msg}`);
    }
  }

  function toggleRecordClip(): void {
    setError('');
    if (!micStreamRef.current || !micActive) {
      setError('Start the microphone first.');
      return;
    }
    if (recordingClip && recorderRef.current) {
      recorderRef.current.stop();
      setRecordingClip(false);
      return;
    }
    try {
      clipChunksRef.current = [];
      const rec = new MediaRecorder(micStreamRef.current);
      rec.ondataavailable = (ev: BlobEvent) => {
        if (ev.data.size > 0) clipChunksRef.current.push(ev.data);
      };
      rec.onstop = () => {
        const blob = new Blob(clipChunksRef.current, { type: rec.mimeType || 'audio/webm' });
        if (clipUrl) URL.revokeObjectURL(clipUrl);
        const url = URL.createObjectURL(blob);
        setClipUrl(url);
        setStatus(`Recorded local audio clip (${Math.round(blob.size / 1024)} KiB).`);
      };
      recorderRef.current = rec;
      rec.start();
      setRecordingClip(true);
      setStatus('Recording local microphone clip...');
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setError(`Audio recorder error: ${msg}`);
    }
  }

  function triggerDictation(): void {
    window.dispatchEvent(new Event('strata:dictation'));
    setStatus('Triggered chat dictation.');
  }

  if (!open || typeof document === 'undefined') return null;

  return createPortal(
    <aside
      aria-label="Hakua Local Camera & Microphone"
      style={{
        position: 'fixed',
        right: 16,
        bottom: 76,
        width: 360,
        maxWidth: 'calc(100vw - 32px)',
        zIndex: 1200,
        background: 'var(--bg-elevated, #181a1f)',
        color: 'var(--fg, #f2f4f8)',
        border: '1px solid var(--border, rgba(255,255,255,0.14))',
        borderRadius: 12,
        padding: 12,
        boxShadow: '0 12px 32px rgba(0,0,0,0.45)',
        display: 'flex',
        flexDirection: 'column',
        gap: 10,
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <strong style={{ fontSize: 13 }}>{tr('Hakua Camera & Mic')}</strong>
          {cameraActive && (
            <span style={{ fontSize: 11, padding: '2px 6px', borderRadius: 999, background: '#c62828', color: '#fff' }}>
              LIVE CAM
            </span>
          )}
          {micActive && (
            <span style={{ fontSize: 11, padding: '2px 6px', borderRadius: 999, background: '#ad1457', color: '#fff' }}>
              LIVE MIC
            </span>
          )}
        </div>
        <IconBtn name="x" title={tr('Close (stops camera & mic)')} onClick={closeDrawer} />
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
        <label style={{ fontSize: 11, opacity: 0.8 }}>
          {tr('Camera')}
          <select
            value={selectedCamera}
            onChange={(e) => setSelectedCamera(e.target.value)}
            style={{ width: '100%', marginTop: 3, padding: 4, borderRadius: 6 }}
          >
            {cameras.length === 0 ? (
              <option value="">{tr('Default PC Camera')}</option>
            ) : (
              cameras.map((c) => (
                <option key={c.deviceId} value={c.deviceId}>
                  {c.label}
                </option>
              ))
            )}
          </select>
        </label>
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          style={{
            width: '100%',
            height: cameraActive ? 180 : 0,
            objectFit: 'cover',
            borderRadius: 8,
            background: '#000',
            display: cameraActive ? 'block' : 'none',
          }}
        />
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
          {!cameraActive ? (
            <Btn size="sm" onClick={() => void startCamera()}>
              {tr('Start Camera')}
            </Btn>
          ) : (
            <>
              <Btn size="sm" variant="primary" disabled={disabled} onClick={captureSnapshotToChat}>
                {tr('Capture -> Chat')}
              </Btn>
              <Btn size="sm" onClick={stopCamera}>
                {tr('Stop Camera')}
              </Btn>
            </>
          )}
        </div>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 6, borderTop: '1px solid rgba(255,255,255,0.1)', paddingTop: 8 }}>
        <label style={{ fontSize: 11, opacity: 0.8 }}>
          {tr('Microphone')}
          <select
            value={selectedMic}
            onChange={(e) => setSelectedMic(e.target.value)}
            style={{ width: '100%', marginTop: 3, padding: 4, borderRadius: 6 }}
          >
            {mics.length === 0 ? (
              <option value="">{tr('Default PC Microphone')}</option>
            ) : (
              mics.map((m) => (
                <option key={m.deviceId} value={m.deviceId}>
                  {m.label}
                </option>
              ))
            )}
          </select>
        </label>
        <div style={{ height: 6, borderRadius: 4, background: 'rgba(255,255,255,0.12)', overflow: 'hidden' }}>
          <div
            style={{
              width: `${micLevel}%`,
              height: '100%',
              background: micLevel > 70 ? '#ef5350' : '#4caf50',
              transition: 'width 60ms linear',
            }}
          />
        </div>
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
          {!micActive ? (
            <Btn size="sm" onClick={() => void startMic()}>
              {tr('Start Mic')}
            </Btn>
          ) : (
            <>
              <Btn size="sm" variant="primary" onClick={toggleRecordClip}>
                {recordingClip ? tr('Stop Clip') : tr('Record Clip')}
              </Btn>
              <Btn size="sm" onClick={stopMic}>
                {tr('Stop Mic')}
              </Btn>
            </>
          )}
          <Btn size="sm" disabled={disabled} onClick={triggerDictation}>
            {tr('Voice -> Draft')}
          </Btn>
        </div>
        {clipUrl && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <audio controls src={clipUrl} style={{ height: 28, flex: 1 }} />
            <a href={clipUrl} download="hakua-mic-clip.webm" style={{ fontSize: 11 }}>
              {tr('Save')}
            </a>
          </div>
        )}
      </div>

      {status && <p style={{ margin: 0, fontSize: 11, opacity: 0.85 }}>{status}</p>}
      {error && <p style={{ margin: 0, fontSize: 11, color: '#ff8a80' }}>{error}</p>}
      <p style={{ margin: 0, fontSize: 10, opacity: 0.6 }}>
        {tr('Shortcut: Ctrl+Shift+M · Explicit Start/Stop only · Esc stops all devices')}
      </p>
    </aside>,
    document.body,
  );
}
