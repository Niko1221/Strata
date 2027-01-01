"""CPU regression for string-only enum/const XML values, no engine or network."""
import collections,json,unittest
from serve.frontend import OutputParser,declared_type

def parse(props,values,chunk,stream,recover):
 tools=[{'name':'capture','parameters':{'type':'object','properties':props,'required':list(props)}}]
 parser=OutputParser(thinking=False,tools=tools,stream_tools=stream,recover=recover,declared_only=True)
 text='<tool_call>\n<function=capture>\n'+''.join('<parameter='+k+'>\n'+v+'\n</parameter>\n' for k,v in values.items())+'</function>\n</tool_call>'
 events=[]
 for i in range(0,len(text),chunk):events+=parser.feed(text[i:i+chunk])
 events+=parser.finish('stop');calls=[e.call.arguments for e in events if e.kind=='tool_call']
 chunks=collections.defaultdict(list)
 for e in events:
  if e.kind=='tool_args':chunks[e.call.id].append(e.text)
 return calls,[json.loads(''.join(v)) for v in chunks.values()]

class StringEnumParser(unittest.TestCase):
 def assert_case(self,props,values,expected):
  for recover in (False,True):
   for stream in (False,True):
    for chunk in (1,5,13,4096):
     with self.subTest(recover=recover,stream=stream,chunk=chunk):
      calls,partials=parse(props,values,chunk,stream,recover)
      self.assertEqual(calls,[expected])
      self.assertEqual(json.dumps(calls,sort_keys=True),json.dumps([expected],sort_keys=True))
      if stream:self.assertEqual(json.dumps(partials,sort_keys=True),json.dumps([expected],sort_keys=True))
 def test_enum_lexical_strings(self):
  values=['true','false','1','null','007','[1]','{"x":1}','']
  props={f'p{i}':{'enum':[v,'backup']} for i,v in enumerate(values)};want={f'p{i}':v for i,v in enumerate(values)}
  self.assert_case(props,want,want)
 def test_const_lexical_strings(self):
  values=['true','false','1','null','007','[1]','{"x":1}','']
  props={f'p{i}':{'const':v} for i,v in enumerate(values)};want={f'p{i}':v for i,v in enumerate(values)}
  self.assert_case(props,want,want)
 def test_branch_inference(self):
  p={'anyOf':[{'enum':['true','false']},{'const':'1'}]}
  self.assertEqual(declared_type(p),'string');self.assert_case({'a':p},{'a':'true'},{'a':'true'})
 def test_explicit_types_unchanged(self):
  props={'s':{'type':'string','enum':['true','false']},'b':{'type':'boolean','enum':[True,False]},'i':{'type':'integer','const':1},'n':{'type':'number','enum':[1.25,2.0]}}
  self.assert_case(props,{'s':'true','b':'false','i':'1','n':'1.25'},{'s':'true','b':False,'i':1,'n':1.25})
  self.assertEqual(declared_type({'type':'boolean','const':'true'}),'boolean') # explicit type preserves prior precedence, contradictory schema not repaired
 def test_empty_mixed_enum(self):
  self.assertIsNone(declared_type({'enum':[]}));self.assertIsNone(declared_type({'enum':['true',False]}));self.assertIsNone(declared_type({'enum':['true',None]}));self.assertIsNone(declared_type({'const':False}));self.assertIsNone(declared_type({'enum':'true'}))
  # A genuinely mixed schema keeps existing untyped decode, not coerced into a blanket string.
  self.assert_case({'x':{'enum':['false',True]}},{'x':'true'},{'x':True})
 def test_nested_and_nullable(self):
  props={'obj':{'type':'object','properties':{'s':{'enum':['true']},'n':{'const':'1'}}},'arr':{'type':'array','items':{'enum':['true','007']}},'note':{'type':['string','null']},'count':{'type':['integer','null']}}
  self.assert_case(props,{'obj':'{"s":"true","n":"1"}','arr':'["true","007"]','note':'null','count':'null'},{'obj':{'s':'true','n':'1'},'arr':['true','007'],'note':None,'count':None})
 def test_nonstring_enum_and_object(self):
  self.assert_case({'a':{'enum':[1,2]},'b':{'const':{'k':'true'}}},{'a':'1','b':'{"k":"true"}'},{'a':1,'b':{'k':'true'}})

if __name__=='__main__':unittest.main(verbosity=2)
