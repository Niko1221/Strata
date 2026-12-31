export function onboardingError(message:string){
 if(/(?:not enough.*(?:disk|storage)|disk.*(?:space|full)|ENOSPC)/i.test(message)){
  const needed=message.match(/(?:about\s+)?([\d.]+)\s*GB\s+(?:needed|required)/i)?.[1];
  const free=message.match(/([\d.]+)\s*GB\s+(?:free|available)/i)?.[1];
  return {title:'You need more storage.',message:needed?`This model needs about ${needed} GB.${free?` You have ${free} GB free.`:''}`:'There isn’t enough free space to download this model.',next:'Choose another folder or a smaller model.',storage:true};
 }
 return {title:'Something needs your attention.',message,next:undefined,storage:false};
}
