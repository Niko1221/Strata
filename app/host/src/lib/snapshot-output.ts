type SaveResult = { saved: true; name: string } | { cancelled: true } | { download: true };

export function downloadSnapshot(blob: Blob, filename: string) {
    const link = document.createElement('a');
    link.download = filename;
    link.href = URL.createObjectURL(blob);
    try {
        document.body.append(link);
        link.click();
    } finally {
        link.remove();
        setTimeout(() => URL.revokeObjectURL(link.href), 3000);
    }
}

export function asDataURL(blob: Blob) {
    return new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result));
        reader.onerror = () => reject(reader.error);
        reader.readAsDataURL(blob);
    });
}

/** Only an acknowledged native write has a confirmed filename. Never retry a cancellation as a download. */
export async function saveSnapshot(blob: Blob, filename: string, active: () => boolean,
                                   nativeSave?: (blob: Blob) => Promise<SaveResult>) {
    if (nativeSave) {
        const result = await nativeSave(blob);
        if ('cancelled' in result || !active()) return null;
        if ('saved' in result && result.saved) return result;
        if (!('download' in result && result.download)) throw new Error('Unconfirmed save');
    }
    if (!active()) return null;
    downloadSnapshot(blob, filename);
    return { download: true } as const;
}
