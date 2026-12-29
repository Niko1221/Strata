import { useState } from 'react';
import { tr } from '../lib/i18n';
import { Btn } from './ui';

/** A failed request must not be presented as an off switch or an endless spinner. */
export function useSettingLoad() {
  const [failed, setFailed] = useState(false);
  const [attempt, retry] = useState(0);
  const error = failed ? (
    <span className="row">
      <small role="alert">{tr('Couldn’t load this setting.')}</small>
      <Btn
        size="sm"
        onClick={() => {
          setFailed(false);
          retry(n => n + 1);
        }}
      >
        {tr('Retry')}
      </Btn>
    </span>
  ) : null;
  return { attempt, setFailed, error };
}
