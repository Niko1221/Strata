"""One read-only inventory for the local Run settings picker."""
import json
from types import SimpleNamespace
from unittest.mock import patch

from strata_cli import drafting_cmd as cmd
from strata_control import drafting, qwen4_mtp_repair as repair


def config(tmp_path):
    a = SimpleNamespace(config=tmp_path / 'model.json', family=None, data_dir=tmp_path,
                        mode='auto', options=True, no_split=True)
    a.config.write_text(json.dumps(dict(model_name='qwen3.8-flash-next-gyro-gyro-s',
                                        backend='cuda', mtp=False, args=[])))
    with patch.object(cmd, '_hardware', return_value=('cuda', ['sm_120'])):
        want = cmd._inputs(a)
        assert want['mode'] == 'auto'   # preview Auto even when the last run was Off
        a.options = False
        assert cmd._inputs(a)['mode'] == 'off'
    return a, want


def test_downloaded_mtp_does_not_hide_a_new_drafter(tmp_path):
    a, want = config(tmp_path)
    before = a.config.read_bytes()
    want['mtp_here'] = True
    def rows():
        return cmd._options(a, want, {'args': []}, {'serves': True, 'gb': 1.2}, False)
    assert rows() == [{'id':'mtp', 'state':'ready'}, {'id':'dflash2','state':'download','gb':1.2}]
    pack = drafting.pack_path(tmp_path)
    pack.parent.mkdir(parents=True)
    pack.write_bytes(b'x' * (2 << 20))
    assert [r['state'] for r in rows()] == ['ready','ready']
    assert drafting.decide(**dict(want, mode='mtp')).drafter == 'mtp'
    assert drafting.decide(**dict(want, mode='off')).drafter == 'off'
    want['mtp_here'] = False
    assert [r['state'] for r in rows()] == ['download','ready']
    pack.unlink()
    assert [r['state'] for r in rows()] == ['download','download']
    want['slots_none'] = True
    assert rows()[1]['state'] == 'unavailable'
    assert a.config.read_bytes() == before


def test_qwen4_review_and_recheck_use_the_same_size(tmp_path):
    a, want = config(tmp_path)
    want.update(model_name='qwen4-35b-a3b', mtp_here=False)
    with patch.object(repair, 'route_of', return_value='main'), patch.object(repair, 'layer_present', return_value=False), \
         patch.object(repair, 'own_files', return_value=False), patch.object(repair, 'download_gb', return_value=2.345678):
        rows = cmd._options(a, want, {'args': []}, {'serves': False}, True)
        assert rows[0] == {'id':'mtp','state':'download','gb':cmd._qwen4_mtp_gb(a)}
        assert rows[1]['state'] == 'unavailable'


def test_qwen4_saved_gguf_path_is_not_proof_of_a_runtime(tmp_path):
    a, _ = config(tmp_path)
    layer = tmp_path / 'rt'
    layer.mkdir()
    a.config.write_text(json.dumps(dict(model_name='qwen4-35b-a3b-gsq-rco-q4_k_s',
                                       qwen4_mtp=str(layer), backend='cuda', args=[])))
    with patch.object(cmd, '_hardware', return_value=('cuda', ['sm_120'])), \
         patch.object(drafting, 'installed_qwen4_engine_exe', return_value=None):
        assert cmd._inputs(a)['mtp_here'] is False
        (layer / 'dense.bin').write_bytes(b'layer')
        assert cmd._inputs(a)['mtp_here'] is True
        (layer / 'dense.bin').unlink()
        assert cmd._inputs(a)['mtp_here'] is False
