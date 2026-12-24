import { useCallback, useEffect, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import { Btn, IconBtn } from './ui';

/** Live camera capture: getUserMedia → <video> preview → a JPEG frame, handed to the caller
 *  as a File so it rides the existing photo-attach path (IndexedDB → /api/chat/upload → the
 *  engine's vision embeddings). Mirrors the dictation component's permission handling. */
export function CameraCapture({ onShot, onClose }: {
    onShot: (file: File) => void;
    onClose: () => void;
}) {
    const videoRef = useRef<HTMLVideoElement | null>(null);
    const streamRef = useRef<MediaStream | null>(null);
    const [error, setError] = useState<string | null>(null);
    const [ready, setReady] = useState(false);
    const [facing, setFacing] = useState<'environment' | 'user'>('environment');

    const stop = useCallback(() => {
        streamRef.current?.getTracks().forEach(t => t.stop());
        streamRef.current = null;
    }, []);

    useEffect(() => {
        let cancelled = false;
        const media = navigator.mediaDevices as MediaDevices | undefined;
        if (!media?.getUserMedia) {
            setError(tr('This browser cannot open the camera. Use a browser with camera support, or attach a picture instead.'));
            return;
        }
        media.getUserMedia({ video: { facingMode: facing, width: { ideal: 1920 }, height: { ideal: 1080 } }, audio: false })
            .then(stream => {
                if (cancelled) { stream.getTracks().forEach(t => t.stop()); return; }
                streamRef.current = stream;
                if (videoRef.current) {
                    videoRef.current.srcObject = stream;
                    void videoRef.current.play().catch(() => { /* autoplay is allowed: muted stream */ });
                }
            })
            .catch(err => {
                if (cancelled) return;
                const name = String((err as { name?: string }).name ?? '');
                setError(name === 'NotAllowedError'
                    ? tr('Camera access was denied. Allow it in your browser, then try again.')
                    : name === 'NotFoundError'
                        ? tr('No camera is available. Check the camera connection, or attach a picture instead.')
                        : tr('The camera could not start. Try again or attach a picture instead.'));
            });
        return () => { cancelled = true; stop(); };
    }, [facing, stop]);

    const shoot = () => {
        const video = videoRef.current;
        if (!video || !video.videoWidth) return;
        const side = Math.min(1, 2048 / Math.max(video.videoWidth, video.videoHeight));
        const canvas = document.createElement('canvas');
        canvas.width = Math.max(1, Math.round(video.videoWidth * side));
        canvas.height = Math.max(1, Math.round(video.videoHeight * side));
        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        canvas.toBlob(blob => {
            if (!blob) { setError(tr('The picture could not be captured. Try again.')); return; }
            stop();
            onShot(new File([blob], `camera-${Date.now()}.jpg`, { type: 'image/jpeg' }));
        }, 'image/jpeg', 0.92);
    };

    return (
        <div className="camera-capture" role="dialog" aria-label={tr('Camera')}>
            <div className="camera-capture__head">
                <span>{tr('Camera')}</span>
                <IconBtn name="x" title={tr('Close')} onClick={() => { stop(); onClose(); }}/>
            </div>
            {error
                ? <p className="camera-capture__error" role="alert">{error}</p>
                : <video ref={videoRef} playsInline muted className="camera-capture__video" aria-label={tr('Camera preview')}
                    onLoadedData={event => {
                        if (streamRef.current && event.currentTarget.srcObject === streamRef.current)
                            setReady(true);
                    }}/>}
            <div className="camera-capture__row">
                <Btn size="sm" variant="ghost" onClick={() => { setError(null); setReady(false); stop(); setFacing(f => f === 'environment' ? 'user' : 'environment'); }}>
                    {tr('Flip camera')}
                </Btn>
                <Btn size="sm" variant="primary" disabled={!ready || !!error} onClick={shoot}>{tr('Capture')}</Btn>
                <Btn size="sm" variant="ghost" onClick={() => { stop(); onClose(); }}>{tr('Cancel')}</Btn>
            </div>
        </div>
    );
}
