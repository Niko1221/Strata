import type { ChatMode } from '../lib/types';

/**
 * Custom duotone vector icons for the four Chat modes (Chat only, Ask first, Read only, Auto).
 * Rendered directly without a button-box background; sub-elements carry slow, subtle hover motion.
 */
export function ModeDuotoneIcon({ mode, size = 20 }: { mode: ChatMode; size?: number }) {
  switch (mode) {
    case 'chat':
      return (
        <svg className="mode-duo mode-duo--chat" width={size} height={size} viewBox="0 0 20 20" fill="none" aria-hidden="true" focusable="false">
          <g className="mode-duo__main">
            <path
              className="mode-duo__fill"
              d="M3.1 9.35c0-3.42 3.09-6.15 6.9-6.15s6.9 2.73 6.9 6.15-3.09 6.1-6.9 6.1c-1.18 0-2.29-.26-3.26-.72l-3.14.94.86-2.74A5.57 5.57 0 0 1 3.1 9.35Z"
            />
            <path
              d="M3.1 9.35c0-3.42 3.09-6.15 6.9-6.15s6.9 2.73 6.9 6.15-3.09 6.1-6.9 6.1c-1.18 0-2.29-.26-3.26-.72l-3.14.94.86-2.74A5.57 5.57 0 0 1 3.1 9.35Z"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </g>
          <path
            className="mode-duo__accent"
            d="M7.1 8.25h5.8M7.1 10.85h3.6"
            stroke="currentColor"
            strokeWidth="1.5"
            strokeLinecap="round"
          />
        </svg>
      );
    case 'manual':
      return (
        <svg className="mode-duo mode-duo--manual" width={size} height={size} viewBox="0 0 20 20" fill="none" aria-hidden="true" focusable="false">
          <g className="mode-duo__main">
            <path
              className="mode-duo__fill"
              d="M10 2.45 4.1 4.8v4.55c0 4.05 2.52 7.38 5.9 8.3 3.38-.92 5.9-4.25 5.9-8.3V4.8L10 2.45Z"
            />
            <path
              d="M10 2.45 4.1 4.8v4.55c0 4.05 2.52 7.38 5.9 8.3 3.38-.92 5.9-4.25 5.9-8.3V4.8L10 2.45Z"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </g>
          <path
            className="mode-duo__accent"
            d="m7.45 10.05 1.8 1.85 3.45-3.65"
            stroke="currentColor"
            strokeWidth="1.6"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      );
    case 'plan':
      return (
        <svg className="mode-duo mode-duo--plan" width={size} height={size} viewBox="0 0 20 20" fill="none" aria-hidden="true" focusable="false">
          <path
            className="mode-duo__lines"
            d="M3.4 5.1h6.4M3.4 8.2h4.1M3.4 11.3h3.2"
            stroke="currentColor"
            strokeWidth="1.45"
            strokeLinecap="round"
          />
          <g className="mode-duo__lens">
            <circle className="mode-duo__fill" cx="11.4" cy="10.6" r="4.35" />
            <circle cx="11.4" cy="10.6" r="4.35" stroke="currentColor" strokeWidth="1.5" />
            <path d="m14.55 13.75 2.65 2.65" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
          </g>
        </svg>
      );
    case 'bypass':
      return (
        <svg className="mode-duo mode-duo--auto" width={size} height={size} viewBox="0 0 20 20" fill="none" aria-hidden="true" focusable="false">
          <g className="mode-duo__main">
            <path
              className="mode-duo__fill"
              d="M10.95 2.35 4.65 10.6h4.45l-.85 6.95 6.85-8.45h-4.55l.4-6.75Z"
            />
            <path
              d="M10.95 2.35 4.65 10.6h4.45l-.85 6.95 6.85-8.45h-4.55l.4-6.75Z"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </g>
          <path
            className="mode-duo__spark"
            d="M16.15 2.9v2.4M14.95 4.1h2.4"
            stroke="currentColor"
            strokeWidth="1.4"
            strokeLinecap="round"
          />
        </svg>
      );
  }
}
