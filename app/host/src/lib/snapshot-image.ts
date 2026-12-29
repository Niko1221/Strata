import { speedScale } from './monitor-chart';
import type { snapshotCard } from './snapshot-card';

type Card = ReturnType<typeof snapshotCard>;
const ink = '#f5f8ff', muted = '#b2c4d6', mint = '#55e1b4';

/** The export has its own fixed dark palette, independent of the app's window and theme. */
export async function renderSnapshot(card: Card, signal: AbortSignal): Promise<Blob> {
    const logo = new Image();
    logo.crossOrigin = 'anonymous';
    logo.src = '/brand/strata-lockup-dark.svg';
    await Promise.all([document.fonts.ready, logo.decode().catch(() => undefined)]);
    signal.throwIfAborted();

    const canvas = document.createElement('canvas');
    canvas.width = 1600;
    canvas.height = 900;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas unavailable');
    const font = getComputedStyle(document.documentElement).getPropertyValue('--st-font').trim() || 'system-ui';
    const text = (t: string, x: number, y: number, size: number, weight = 500, color = ink, width = 1450, align: CanvasTextAlign = 'left') => {
        ctx.font = weight + ' ' + size + 'px ' + font;
        ctx.fillStyle = color;
        ctx.textAlign = align;
        ctx.fillText(t, x, y, width);
        return Math.min(width, ctx.measureText(t).width);
    };
    ctx.direction = 'ltr';
    ctx.fillStyle = '#101826';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    const glow = ctx.createRadialGradient(1590, 50, 0, 1590, 50, 950);
    glow.addColorStop(0, '#1c413f');
    glow.addColorStop(1, '#10182600');
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#ffffff2b';
    ctx.fillRect(74, 152, 1452, 2);
    ctx.fillRect(74, 770, 1452, 2);
    if (logo.naturalWidth) ctx.drawImage(logo, 69, 55, 213, 56);
    else text('Strata', 72, 100, 54, 700);
    text(card.badge, 1526, 98, 30, 500, muted, 1200, 'right');
    text(card.title, 72, 252, 62, 700);
    text(card.subtitle, 74, 310, 33, 400, muted);
    text(card.label, 74, 439, 36, 500, mint, 605);
    const valueWidth = text(card.value, 65, 620, 171, 900, ink, 465);
    text(card.unit, 80 + valueWidth, 617, 50, 500, muted);
    text(card.note, 74, 698, 36, 500, ink, 605);
    text(card.footer, 74, 849, 35, 500, muted, 960);
    text(card.footerValue, 1526, 849, 38, 700, ink, 450, 'right');

    const x = 779, y = 415, width = 732, height = 244;
    if (card.queueCount) {
        text(card.plotLabel, x, 439, 36, 500, mint, width);
        text(card.queueCount, x, 620, 171, 900, ink, width);
    } else if (card.history.length) {
        const { top, divisions } = speedScale(Math.max(...card.history.map(n => n ?? 0)));
        for (let i = 0; i <= divisions; i++) {
            const row = y + i * height / divisions;
            ctx.fillStyle = '#ffffff25';
            ctx.fillRect(x, row, width, 2);
            text(String(Number((top * (1 - i / divisions)).toPrecision(3))), x - 23, row + 9, 26, 400, muted, 72, 'right');
        }
        const fill = ctx.createLinearGradient(0, y, 0, y + height);
        fill.addColorStop(0, '#55e1b455');
        fill.addColorStop(1, '#55e1b405');
        ctx.lineWidth = 5;
        ctx.lineJoin = 'round';
        ctx.strokeStyle = mint;
        let start = 0;
        card.history.forEach((value, i, samples) => {
            if (value === null) return;
            const px = x + card.x[i] * width / 100, py = y + height * (1 - value / top);
            if (samples[i - 1] == null || card.breaks[i - 1]) {
                start = px;
                ctx.beginPath();
                ctx.moveTo(px, py);
            } else ctx.lineTo(px, py);
            if (samples[i + 1] != null && !card.breaks[i]) return;
            ctx.stroke();
            ctx.lineTo(px, y + height);
            ctx.lineTo(start, y + height);
            ctx.fillStyle = fill;
            ctx.fill();
            if (start === px || i === samples.length - 1) {
                ctx.beginPath();
                ctx.arc(px, py, 9, 0, Math.PI * 2);
                ctx.fillStyle = mint;
                ctx.fill();
            }
        });
        text(card.plotLabel, x, 717, 29, 400, muted, width);
    } else text(card.plotLabel, x + width / 2, 557, 32, 500, muted, width, 'center');

    return new Promise((resolve, reject) => canvas.toBlob(blob =>
        blob ? resolve(blob) : reject(new Error('PNG unavailable')), 'image/png'));
}
