/** Decorative brand artwork. The neutral and happy SVGs share everything except the eyes. */
export function StrataCharacter({ size, happy = false }: { size: number; happy?: boolean }) {
    return <svg className="strata-character" viewBox="0 0 48 48" width={size} height={size} aria-hidden="true" focusable="false">
        <rect x="14.6" y="37" width="4.4" height="7.6" rx="1.6"/>
        <rect x="29" y="37" width="4.4" height="7.6" rx="1.6"/>
        <g className="strata-character__body">
            <rect x="13" y="12" width="22" height="24" rx="3"/>
            <rect x="11" y="9" width="26" height="7" rx="3.5" fill="currentColor"/>
            <rect x="5" y="20.5" width="38" height="7" rx="3.5" fill="var(--st-accent)"/>
            <rect x="11" y="32" width="26" height="7" rx="3.5" fill="currentColor"/>
            {happy ? <path className="strata-character__eyes" d="M16.5 25.4l2.15-2.6 2.15 2.6M27.2 25.4l2.15-2.6 2.15 2.6"
                fill="none" stroke="#0b0d10" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" vectorEffect="non-scaling-stroke"/>
                : <g fill="#0b0d10">
                    <rect x="17.5" y="21.7" width="2.3" height="4.6" rx=".9"/>
                    <rect x="28.2" y="21.7" width="2.3" height="4.6" rx=".9"/>
                </g>}
        </g>
    </svg>;
}
