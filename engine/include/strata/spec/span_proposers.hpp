#pragma once
#include "strata/spec/draft_controller.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include <string>
#include <string_view>
#include <array>
#include <algorithm>
#include <memory>

namespace strata::spec {
namespace records {
using Text=std::string;
using Row=std::vector<Text>;
using Rows=std::vector<Row>;
using Ids=DraftController::Ids;
inline bool exact(ShadowCodec c,const Text& text,Ids& tok) {
    Text decoded;
    return c.encode && c.decode && !text.empty() && text.size()<=65536 &&
           c.encode(c.ctx,text.data(),text.size(),tok) && !tok.empty() &&
           c.decode(c.ctx,tok.data(),tok.size(),decoded) && decoded==text;
}
inline Text trim(const Text& x) {
    auto a=x.find_first_not_of(" \t\r\n");
    return a==Text::npos ? Text{} : x.substr(a,x.find_last_not_of(" \t\r\n")-a+1);
}
inline bool valid(const Row& r) {
    if(r.empty() || r.size()>32)return false;
    for(auto& x:r)if(x.empty() || x.size()>256 || x.find_first_of("\r\n\\\"<>")!=Text::npos)return false;
    return true;
}
// Split outside quotes. Quoted delimiters are data. Unsupported escapes fail closed.
inline Row split(const Text& s,const Text& sep) {
    Row r;
    size_t a=0;
    bool quoted=false;
    for(size_t i=0;i<s.size();) {
        if(s[i]=='"')quoted=!quoted;
        if(!quoted && s.compare(i,sep.size(),sep)==0){
            r.push_back(trim(s.substr(a,i-a)));
            a=i+=sep.size();if(r.size()>32)return {};
        } else ++i;
    }
    if(quoted)return {};
    r.push_back(trim(s.substr(a)));
    return r;
}
inline Row fields(Text s) {
    if(s.empty() || s.size()>8192)return {};
    if(s.front()=='<') {
        Row cells;
        for(size_t a=0;;) {
            auto b=s.find('>',a);if(b==Text::npos)break;
            auto e=s.find('<',b+1);if(e==Text::npos)break;
            if(e>b+1 && s.compare(e,2,"</")==0)cells.push_back(s.substr(b+1,e-b-1));
            a=e;
        }
        return valid(cells)?cells:Row{};
    }
    bool object=s.front()=='{' && s.back()=='}';
    if(object)s=s.substr(1,s.size()-2);
    if(s.empty())return {};
    if(s.front()=='|' && s.back()=='|' && s.size()>1)s=s.substr(1,s.size()-2);
    for(auto sep:{"\t","|","、",","}) {
        Row values=split(s,sep);
        if(values.size()<2 && !object)continue;
        int keyed=0;
        for(Text& col:values){
            bool quoted=false;
            bool found=false;
            for(size_t i=0;i<col.size() && !found;++i) {
                if(col[i]=='"')quoted=!quoted;
                if(quoted)continue;
                for(Text op:{"=","＝",":","："})if(col.compare(i,op.size(),op)==0){
                    col=trim(col.substr(i+op.size()));++keyed;found=true;break;
                }
            }
            if(col.size()>=2 && col.front()=='"' && col.back()=='"')col=col.substr(1,col.size()-2);
        }
        if((keyed && keyed!=int(values.size())) || (object && keyed!=int(values.size())))continue;
        if(valid(values))return values;
    }
    return {};
}
// Return the first balanced JSON object, respecting quoted braces.
inline size_t end_object(const Text& text,size_t p) {
    bool q=false;
    int depth=0;
    for(;p<text.size();++p){
        char c=text[p];
        if(q && c=='\\'){++p;continue;}
        if(c=='"')q=!q;
        if(q)continue;
        if(c=='{')++depth;
        if(c=='}' && --depth==0)return p+1;
    }
    return Text::npos;
}
inline Rows read_rows(const Text& prompt) {
    Rows rows;
    for(size_t pos=0;pos<prompt.size() && rows.size()<1024;) {
        auto e=prompt.find('\n',pos);
        auto s=trim(prompt.substr(pos,e-pos));
        pos=e==Text::npos?prompt.size():e+1;
        if(!s.empty() && (s[0]=='[' || s[0]=='{') && s.find('{')!=Text::npos) {
            auto p=s.find('{');
            while(p!=Text::npos && rows.size()<1024) {
                auto z=end_object(s,p);if(z==Text::npos){rows.emplace_back();break;}
                rows.push_back(fields(s.substr(p,z-p)));
                p=s.find('{',z);
            }
        }else rows.push_back(fields(s));
    }
    return rows;
}
struct Format {
    Text prefix,first,second,separator;
    bool array=false;
    bool extract(const Text& out){
        size_t a=out.find_first_not_of(" \t\r\n");
        if(a==Text::npos)return false;
        array=out[a]=='[';
        if(array)a=out.find_first_not_of(" \t\r\n",a+1);
        if(a==Text::npos)return false;
        prefix=out.substr(0,a);
        size_t b,d,e;
        if(array){
            if(out[a]!='{')return false;
            b=end_object(out,a);if(b==Text::npos)return false;
            d=out.find_first_not_of(" \r\n\t,",b);
            if(d==Text::npos || out[d]!='{' || out.substr(b,d-b).find(',')==Text::npos)return false;
            e=end_object(out,d);
        }else{
            b=out.find('\n',a);if(b==Text::npos)return false;
            d=b+1;e=out.find('\n',d);
        }
        if(e==Text::npos || d==e || a==b || b-a>4096)return false;
        first=out.substr(a,b-a);separator=out.substr(b,d-b);second=out.substr(d,e-d);
        return true;
    }
    // Infer substitutions from two adjacent source records and the two fully
    // committed renderings. Ambiguous alignments and partial values abstain.
    Text render(const Rows& rows,size_t from)const {
        struct Slot {size_t start,length,col;};
        const Row& x=rows[from];const Row& y=rows[from+1];
        if(x.empty() || y.size()!=x.size() || from+2>=rows.size() || rows[from+2].size()!=x.size())return {};
        std::vector<Slot> slots;
        for(size_t j=0;j<x.size();++j){
            if(x[j]==y[j] && rows[from+2][j]==x[j])continue;
            auto p=first.find(x[j]);
            while(p!=Text::npos){
                size_t z=p+x[j].size();
                auto edge=[](char c){return std::string_view("\"\t |,:=><[]{}").find(c)!=Text::npos;};
                auto wide=[&](size_t i){return first.compare(i,3,"＝")==0 || first.compare(i,3,"：")==0 || first.compare(i,3,"、")==0;};
                if((!p || edge(first[p-1]) || (p>=3 && wide(p-3))) && (z==first.size() || edge(first[z]) || wide(z)))
                    slots.push_back({p,x[j].size(),j});
                p=first.find(x[j],z);
            }
        }
        if(slots.empty() || slots.size()>64)return {};
        std::sort(slots.begin(),slots.end(),[](Slot a,Slot b){return a.start<b.start;});
        Text text=prefix+first;
        for(size_t i=from+1;i<rows.size() && rows[i].size()==x.size() && i<from+256;++i) {
            Text record;
            size_t prev=0;
            for(auto s:slots){
                if(s.start<prev)return {};
                record.append(first,prev,s.start-prev);
                record+=rows[i][s.col];prev=s.start+s.length;
            }
            record.append(first,prev,Text::npos);
            if(i==from+1 && record!=second)return {};
            if(text.size()+record.size()+separator.size()>65535)break;
            text+=separator;text+=record;
        }
        return text+(array?"]":"\n");
    }
};
} // namespace records

class RecordTransformProposer final:public DraftController::Proposer {
    using Ids=DraftController::Ids;
    ShadowCodec codec_;
    const Ids prompt_;
    Ids plan_;
    bool tried_=false;
public:
    RecordTransformProposer(const Ids& input,ShadowCodec codec):codec_(codec),prompt_(input){}
    DraftController::Source source()const override{return DraftController::Source::record;}
    void reset()override{plan_.clear();tried_=false;}
    int propose(const Ids& history,int32_t* out,int capacity)override {
        const size_t n=history.size();
        if(!tried_ && n>=8 && n<=512 && codec_.decode && prompt_.size()<=32768){
            std::string seen;
            if(!codec_.decode(codec_.ctx,history.data(),n,seen))return 0;
            records::Format fmt;
            if(!fmt.extract(seen))return 0;
            tried_=true;
            std::string input;
            if(!codec_.decode(codec_.ctx,prompt_.data(),prompt_.size(),input) || input.size()>131072)return 0;
            auto rows=records::read_rows(input);
            int attempts=0;
            for(size_t r=0;r+2<rows.size();++r) {
                if(rows[r].empty() || rows[r].size()!=rows[r+2].size())continue;
                auto text=fmt.render(rows,r);
                if(text.empty() || text.compare(0,seen.size(),seen))continue;
                if(++attempts>8){plan_.clear();return 0;}
                Ids guess;
                if(!records::exact(codec_,text,guess) || guess.size()<n+7 ||
                   !std::equal(history.begin(),history.end(),guess.begin()))continue;
                if(!plan_.empty() && plan_!=guess){plan_.clear();return 0;}
                plan_=std::move(guess);
            }
        }
        if(n>plan_.size() || !std::equal(history.begin(),history.end(),plan_.begin())){plan_.clear();return 0;}
        int take=capacity>=15 && plan_.size()-n>=15 ? 15 : capacity>=7 && plan_.size()-n>=7 ? 7 : 0;
        if(take)std::copy_n(plan_.data()+n,take,out);
        return take;
    }
};
class VerbatimAnchorProposer final:public DraftController::Proposer {
    using Ids=DraftController::Ids;
    const Ids prompt_;
    ShadowCodec codec_;
    bool ready_=false;
public:
    VerbatimAnchorProposer(const Ids& input,ShadowCodec codec):prompt_(input),codec_(codec){}
    DraftController::Source source()const override{return DraftController::Source::verbatim;}
    void reset()override{ready_=false;}
    int propose(const Ids& h,int32_t* out,int capacity)override {
        if(h.size()<16 || prompt_.size()>32768 || capacity<7 || !codec_.decode)return 0;
        auto it=std::search(prompt_.begin(),prompt_.end(),h.end()-16,h.end());
        if(it==prompt_.end() || prompt_.end()-it<23 || std::search(it+1,prompt_.end(),h.end()-16,h.end())!=prompt_.end())return 0;
        if(!ready_){
            std::string s;
            if(!codec_.decode(codec_.ctx,h.data(),h.size(),s))return 0;
            size_t a=0;int lines=0;
            for(auto b=s.find('\n');b!=s.npos;a=b+1,b=s.find('\n',a))
                lines+=!records::trim(s.substr(a,b-a)).empty();
            if(lines<2)return 0;
            ready_=true;
        }
        int take=capacity>=15 && prompt_.end()-it>=31?15:7;
        std::string text;
        Ids check;
        if(!codec_.decode(codec_.ctx,&*it,16+take,text) || !records::exact(codec_,text,check) ||
           check.size()!=size_t(16+take) || !std::equal(check.begin(),check.end(),it))return 0;
        std::copy_n(it+16,take,out);
        return take;
    }
};
} // namespace strata::spec
