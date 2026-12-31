import type { ServingState } from './types';

/** The host includes tunnel startup and shutdown in otherDevices. A LAN
 * listener can also be started independently of the sharing switch. */
export function servingReach({ running, access, localUrl, baseUrl, sharing, tunnel }: ServingState) {
  const tunnelActive = tunnel?.status === 'starting' || tunnel?.status === 'connected' || tunnel?.status === 'stopping';
  let loopback = false;
  try {
    const { hostname } = new URL(localUrl || baseUrl);
    loopback = hostname === 'localhost' || hostname === '[::1]' || /^127\.\d+\.\d+\.\d+$/.test(hostname);
  } catch { /* An unknown address cannot establish local-only access. */ }
  const viaTunnel = tunnelActive && loopback && !sharing?.active;
  const external = !!(access.otherDevices || !loopback || sharing?.active || tunnelActive || tunnel?.external?.own.length);
  const label = !running ? 'API stopped'
    : !external ? 'Only this computer'
    : viaTunnel && tunnel.status === 'starting' ? 'Connecting to Cloudflare…'
    : viaTunnel && tunnel.status === 'stopping' ? 'Stopping the tunnel…'
    : 'Other devices can connect';
  return { label, external, tunnelActive };
}
