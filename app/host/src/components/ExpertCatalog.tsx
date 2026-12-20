import { useEffect, useState } from 'react';
import { api } from '../lib/client';
import { currentLanguage, tr } from '../lib/i18n';
import { museText as t } from '../lib/muse-run';

type Entry = { id:string; label:string; group:string };
const ja:Record<string,string> = {
  ds_experts:'DeepSeekのエキスパート数', q36_memory:'Q36のエキスパート用メモリ', cache_type_k:'KVキャッシュのK形式', cache_type_v:'KVキャッシュのV形式',
  spin8_mode:'Spin(8) 回転モード', spin8_native_config:'Spin(8) 設定ファイル', spin8_native_sha256:'Spin(8) 検証用SHA-256',
  dense_kv:'Q38 DenseのKV形式', output_language:'出力言語', reasoning_budget_tokens:'推論トークン上限', fit_max_tokens:'出力上限を自動調整',
  anthropic_thinking:'Anthropicの思考設定', effort_position:'推論強度の指定位置', aliases:'APIのモデル別名', idle_unload_s:'待機後の自動解放',
  lazy_load:'初回リクエストで読み込み', mtp:'ドラフト層（MTP）', qwen38_loop_passes:'Qwen3.8の反復回数', qwen38_loop_cuda_profile:'Qwen3.8反復用CUDAプロファイル',
  ling_mtp:'Lingのドラフト層', effort:'既定の推論強度', nemo_effort:'Nemoの推論強度', q4_mtp:'Qwen4のドラフト層', q4_loop:'Qwen4の反復',
  ling_skip:'Lingのエキスパート省略', thinking:'思考モード', drafting:'投機的デコード', batchMtp:'リクエスト別MTP', parallel:'同時リクエスト数',
  engine_silence_s:'エンジン無応答のタイムアウト', api_monitor:'API監視', layer_split:'レイヤー分割', gpu_order:'GPUの順序',
  split_skip_if_fits:'1枚に収まる場合は分割を省略', vram_elastic:'VRAMの動的調整', vram_reserve_mib:'VRAMの予約量',
  prompt_cache_spread:'プロンプトキャッシュの分散', vision_tokens:'画像トークン上限', vision_min_tokens:'画像トークン下限',
  mcp_timeout_s:'MCPのタイムアウト', mcp_max_rounds:'MCPの最大呼び出し回数', mcp_max_result_chars:'MCPの結果の最大文字数',
  deepseek_speedups:'DeepSeekの高速化', faster_long_prompts:'長いプロンプトの高速化', faster_12gb_nvidia:'NVIDIA 12 GBの高速化',
  faster_radeon_9000:'Radeon 9000の高速化', route_tail_skip:'寄与の小さいエキスパートの省略',
};
export function ExpertCatalog() {
  const [items,setItems] = useState<Entry[]>([]);
  const [query,setQuery] = useState('');
  useEffect(()=>{
    const controller = new AbortController();
    api.get<Entry[]>('/api/native/expert-catalog',controller.signal).then(setItems).catch(()=>{});
    return ()=>controller.abort();
  },[]);
  if (!items.length) return null;
  const label = (f:Entry)=>currentLanguage()==='ja' ? ja[f.id] ?? tr(f.label) : tr(f.label);
  const rows = items.filter(f=>[label(f),f.id,tr(f.group)].join(' ').toLowerCase().includes(query.trim().toLowerCase()));
  return <details className="st-card native-settings">
    <summary className="native-settings__summary">{t('全モデルの上級設定一覧','Expert settings across all models')} · {items.length}</summary>
    <p className="small muted">{t('モデルに対応する項目は準備後に上の設定欄で変更できます。この一覧は参照用です。','Edit supported options above after preparing a model. This list is for reference.')}</p>
    <input className="st-input" type="search" value={query} aria-label={t('設定を検索','Search settings')} placeholder={t('項目名または設定IDを検索','Search by name or ID')} onChange={e=>setQuery(e.target.value)}/>
    {!rows.length && <p>{t('該当する設定はありません。','No matching settings.')}</p>}
    {[...new Set(rows.map(f=>f.group))].map(group=><section className="native-settings-group" key={group}>
      <h3 className="h4">{tr(group)}</h3>
      {rows.filter(f=>f.group===group).map(f=><div className="native-setting-row" key={f.id}><span>{label(f)}</span><small className="muted">{f.id}</small></div>)}
    </section>)}
  </details>;
}
