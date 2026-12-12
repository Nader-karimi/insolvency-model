"""Exercise the full app with real Plotly figures and a stub Streamlit interface.
Does not verify browser behavior or Render deployment.
"""
import sys,runpy,types
from pathlib import Path

class Stub(types.ModuleType):
    def __init__(self,overrides):
        super().__init__('streamlit');self.sidebar=self;self.charts=[];self.metrics={};self.overrides=overrides;self.messages=[]
    def __enter__(self):return self
    def __exit__(self,*args):return False
    def columns(self,n):return [self]*n
    def tabs(self,n):return [self]*len(n)
    def expander(self,*args,**kwargs):return self
    def cache_resource(self,*args,**kwargs):return lambda fn:fn
    def number_input(self,label,*args,**kwargs):return self.overrides.get(label,kwargs['value'])
    def slider(self,*args,**kwargs):return kwargs.get('value',args[3] if len(args)>3 else None)
    def select_slider(self,label,*args,**kwargs):return self.overrides.get(label,kwargs['value'])
    def plotly_chart(self,fig,**kwargs):
        fig.to_json();self.charts.append(fig)
    def metric(self,label,value,*args,**kwargs):self.metrics[label]=value
    def warning(self,msg,*args,**kwargs):self.messages.append(str(msg))
    def stop(self):raise RuntimeError('Streamlit stop')
    def __getattr__(self,name):
        def func(*args,**kwargs):return None
        return func

root=Path(__file__).parents[1]
sys.path.insert(0,str(root))
label='Model-implied 1-year boundary probability'
cases=[
    ('default',{},'3.9%',11),
    ('manuscript baseline',{'Initial equity':80000.,'Minimum required equity':60000.,'30-day net cash outflow (NCOF)':115000.,'HJB eligible HQLA':120000.,'HJB NPL / gross loans':.10},'37.1%',11),
    ('manuscript adverse',{'Initial equity':66000.,'Minimum required equity':60000.,'30-day net cash outflow (NCOF)':155000.,'HJB eligible HQLA':92000.,'HJB NPL / gross loans':.18,'Model risk threshold for boundary':.2},'91.7%',11),
    ('exact capacity face',{'30-day net cash outflow (NCOF)':37500.},'100.0%',11),
    ('outside nonabsorbed domain',{'Initial equity':25000.},'Outside domain',10),
]
for name,overrides,expected,min_charts in cases:
    stub=Stub(overrides);sys.modules['streamlit']=stub
    runpy.run_path(str(root/'app.py'),run_name='__main__')
    assert stub.metrics[label]==expected,(name,stub.metrics[label])
    assert len(stub.charts)>=min_charts,(name,len(stub.charts))
    if name=='exact capacity face':assert any('no continuing HJB policy' in msg for msg in stub.messages)
    print(f'{name}: PASS — {expected}, {len(stub.charts)} real Plotly figures serialized')
