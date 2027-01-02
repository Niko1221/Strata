/** The language name of a code fence or a file name. Kept apart from the highlighter (syntax.ts, which carries the Prism grammars) so a code block can name its language before the grammars have loaded. */
const aliases:Record<string,string>={ts:'typescript',tsx:'tsx',mts:'typescript',cts:'typescript',js:'javascript',jsx:'jsx',mjs:'javascript',cjs:'javascript',py:'python',pyw:'python',pyi:'python',md:'markdown',mdx:'markdown',markdown:'markdown',html:'markup',htm:'markup',xml:'markup',svg:'markup',vue:'markup',svelte:'markup',astro:'markup',json:'json',jsonc:'json',jsonl:'json',css:'css',scss:'css',less:'css',sass:'css',sh:'bash',shell:'bash',bash:'bash',zsh:'bash',ps1:'bash',bat:'bash',cmd:'bash',cmake:'bash',mk:'bash',makefile:'bash',dockerfile:'bash',yml:'yaml',yaml:'yaml',rs:'rust',go:'go',java:'java',c:'c',h:'c',cc:'cpp',cpp:'cpp',cxx:'cpp',hh:'cpp',hpp:'cpp',hxx:'cpp',cu:'cpp',cuh:'cpp',cuda:'cpp',inl:'cpp',ipp:'cpp',metal:'cpp',hlsl:'cpp',glsl:'cpp',cs:'csharp',csharp:'csharp',sql:'sql',typescript:'typescript',javascript:'javascript',python:'python',rust:'rust'};
const labels:Record<string,string>={typescript:'TypeScript',tsx:'TSX',javascript:'JavaScript',jsx:'JSX',python:'Python',markdown:'Markdown',html:'HTML',htm:'HTML',xml:'XML',svg:'SVG',markup:'HTML',json:'JSON',jsonc:'JSONC',jsonl:'JSONL',css:'CSS',scss:'SCSS',less:'LESS',sass:'Sass',bash:'Shell',sh:'Shell',shell:'Shell',zsh:'Zsh',powershell:'PowerShell',ps1:'PowerShell',bat:'Batch',cmd:'Batch',yaml:'YAML',yml:'YAML',rust:'Rust',go:'Go',java:'Java',c:'C',h:'C/C++',cpp:'C++',cc:'C++',cxx:'C++',hh:'C++',hpp:'C++',hxx:'C++',inl:'C++',ipp:'C++',cu:'CUDA',cuh:'CUDA',cuda:'CUDA',metal:'Metal',hlsl:'HLSL',glsl:'GLSL',wgsl:'WGSL',cmake:'CMake',csharp:'C#',cs:'C#',sql:'SQL',toml:'TOML',dockerfile:'Dockerfile',makefile:'Makefile',mk:'Makefile',zig:'Zig',lua:'Lua',proto:'Protobuf',graphql:'GraphQL',gql:'GraphQL',vue:'Vue',svelte:'Svelte',astro:'Astro',diff:'Diff'};
export function codeLanguage(value:string,filename=false){
 const input=filename?(value.split(/[?#]/)[0].split('.').at(-1)??''):value.trim().split(/\s/)[0].toLowerCase();
 return aliases[input.toLowerCase()]??'plain';
}
export function codeLanguageLabel(value:string):string{
 const raw=value.trim().split(/\s/)[0].toLowerCase();
 if(!raw)return '';
 return labels[raw]??labels[aliases[raw]??'']??raw;
}
