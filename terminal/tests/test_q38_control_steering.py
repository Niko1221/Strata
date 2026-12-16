"""Host-generated run files through the actual Control spawn boundary."""
import hashlib
import json
import os
import sys
import struct
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from serve import server
from .test_qwen38_dense import fixture


@pytest.mark.parametrize('nine,mode', [(True,'add'),(False,'project')])
def test_host_to_q38(tmp_path, nine, mode):
    model = fixture(tmp_path/'model.gguf', nine=nine)
    vector = tmp_path/'test vector.gguf'
    layer, width = (32,4096) if nine else (64,5120)
    def string(s):
        return struct.pack('<Q',len(s))+s.encode()
    header = (b'GGUF'+struct.pack('<IQQ',3,1,1)+string('general.architecture')+struct.pack('<I',8)
              +string('controlvector')+string(f'direction.{layer}')+struct.pack('<IQIQ',1,width,0,0))
    data = header+b'\0'*(-len(header)%32)+struct.pack('<f',1)*width
    vector.write_bytes(data)
    script = """
    import {denseRunConfig} from './q38-dense-contract.mjs';
    import {denseAdapterAccepts,steeringArgs,validateSteering} from './activation-steering.mjs';
    const [model,path,n,mode]=process.argv.slice(1);
    const v=validateSteering({enabled:true,path,start:+n,end:+n,mode,scale:-0.25});
    const cfg=denseRunConfig({arch:'qwen38_dense',backend:'cuda',native_runner:'qwen38_dense',
        args:['--model',model],args_written:['--model',model],activation_steering:v,dense_kv:'f16'});
    const [python,dir]=process.argv.slice(5);
    if(!denseAdapterAccepts({python,dir},cfg))throw Error('adapter rejected');
    cfg.args.push(...steeringArgs(v));cfg.args_written=[...cfg.args];
    console.log(JSON.stringify(cfg));
    """
    cfg=json.loads(subprocess.check_output(['node','--input-type=module','-e',script,str(model),str(vector),str(layer),mode,
                   sys.executable,str(Path(__file__).resolve().parents[1])],env={**os.environ,'NODE_OPTIONS':''},
                   cwd=Path(__file__).resolve().parents[2]/'app/host/server',timeout=15))
    cfg['ui_steering_sha256']=hashlib.sha256(data).hexdigest()
    args=server.engine_args(cfg)
    assert args == cfg['args'] and '--control-vector-scaled' not in cfg['user_args']
    class StopSpawn(BaseException):
        pass
    # The fake engine now also needs a capability receipt before spawn.
    help_text = '--control-vector-scaled FILE:SCALE --control-vector-layer-range START END --cvec-mode project|add --cvec-dir per-layer'
    receipt = {'sha256': 'a'*64, 'help': help_text}
    def launch():
        server.StrataEngine('strata-q38',args,cwd=str(tmp_path),env={'STRATA_REQUIRE_DENSE_SESSION_RESET':'1'})
    with patch.object(server,'popen',side_effect=StopSpawn) as spawn, \
         patch.object(server,'q36_probe_capabilities',return_value=receipt) as probe, \
         patch.object(server,'q36_binary_sha256',return_value='a'*64) as digest:
        with pytest.raises(ValueError, match='does not advertise'):
            with patch.dict(receipt, help=''):
                launch()
        with pytest.raises(ValueError, match='changed after capability'):
            digest.return_value = 'b'*64
            launch()
        spawn.assert_not_called()
        digest.return_value = receipt['sha256']
        with pytest.raises(StopSpawn):
            launch()
        probe.assert_called_with('strata-q38', vector_help=True)
        spawn.assert_called_once()
    for key in ('cache_type_k', 'cache_type_v'):
        with pytest.raises(ValueError):
            server.engine_args({**cfg, key:'f16'})
    assert spawn.call_args.args[1] == ['strata-q38','--serve',*cfg['args']]
    for i,val in [(-1,'global'),(-3,'other'),(-4,True),(-5,'0'),(-4,str(layer+1)),(-8,str(vector)+':NaN'),(-7,'--other')]:
        bad: list = args.copy()
        bad[i]=val
        with pytest.raises(ValueError):
            server.engine_args(dict(cfg,args=bad,args_written=bad))
    for change in [dict(user_args=['--cache-type-k','f16']),dict(args=args+args[-9:],args_written=args+args[-9:]),
                   dict(ui_steering_sha256='0'*64),dict(activation_steering={**cfg['activation_steering'],'enabled':1})]:
        with pytest.raises(ValueError):
            server.engine_args({**cfg,**change})
    for blob in [data[:-1],data.replace(b'GGUF',b'FAIL'),data[:-4]+struct.pack('<f',float('nan')),data[:-width*4]+bytes(width*4)]:
        vector.write_bytes(blob)
        with pytest.raises(ValueError):
            server.engine_args(dict(cfg,ui_steering_sha256=hashlib.sha256(blob).hexdigest()))
