/** A generic API entry asks for a destination. Explicit computer links can
 * still open the custom editor. A request is consumed only once. */
type Destination = 'choose' | 'custom';
let wanted: Destination | null = null;

export function requestConnection(destination: Destination = 'choose') { wanted = destination; }
export function takeConnectionRequest() {
    const next = wanted;
    wanted = null;
    return next;
}
