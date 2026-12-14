from flask import Flask, request, jsonify, send_from_directory, Response
from functools import lru_cache
from core.model import CreditModel
from core.features import *
import io, json
app=Flask(__name__,static_folder='frontend',static_url_path='/assets')
app.config['MAX_CONTENT_LENGTH']=10*1024*1024
@lru_cache(maxsize=1)
def model(): return CreditModel()
@app.get('/')
def home(): return app.send_static_file('index.html')
@app.get('/workspace')
def workspace(): return app.send_static_file('workspace.html')
@app.get('/api/metrics')
def metrics(): return jsonify(json.load(open('models/metrics.json')))
@app.get('/api/config')
def config(): return jsonify(rates=model().grade_rate_median,edges=model().band_edges)
REQUIRED=[c for c in RAW_COLS if c!='loan_percent_income']
def validate(d):
    if not set(REQUIRED)<=set(d): raise ValueError('Missing columns: '+', '.join(set(REQUIRED)-set(d)))
    for c, options in [('person_home_ownership',HOME),('loan_intent',INTENT),('loan_grade',GRADES),('cb_person_default_on_file',['Y','N'])]:
        if not d[c].isin(options).all(): raise ValueError('Invalid '+c)
    for c,lo,hi in [('person_age',18,100),('person_income',1,1e9),('person_emp_length',0,60),('loan_amnt',1,1e7),('cb_person_cred_hist_length',0,100),('loan_int_rate',0,100)]:
        d[c]=pd.to_numeric(d[c],errors='raise'); v=d[c]; ok=v.between(lo,hi)
        if c=='loan_int_rate': ok=ok|v.isna()
        if not ok.all(): raise ValueError('Invalid '+c)
    if 'loan_percent_income' not in d or d.loan_percent_income.isna().any(): d['loan_percent_income']=(d.loan_amnt/d.person_income).round(4)
    d['loan_percent_income']=pd.to_numeric(d.loan_percent_income,errors='raise')
    if not np.isfinite(d.loan_percent_income).all() or (d.loan_percent_income<0).any(): raise ValueError('Invalid loan_percent_income')
    return d
@app.post('/api/assess')
def assess():
    try:
        d=validate(pd.DataFrame([request.get_json()])); m=model(); p=float(m.predict_pd(d)[0]); decision,band=m.decision(p); ex,base=m.explain(d,top=7)
        amounts=np.arange(500,35001,500); scenarios=pd.concat([d]*len(amounts),ignore_index=True); scenarios['loan_amnt']=amounts; scenarios['loan_percent_income']=(scenarios.loan_amnt/scenarios.person_income).round(4)
        return jsonify(pd=p,decision=decision,band=band,ratio=float(d.loan_percent_income.iloc[0]),grade_rate=next(x['rate'] for x in m.metrics['eda']['by_grade'] if x['name']==d.loan_grade.iloc[0]), factors=ex.to_dict('records'),base=base,amounts=amounts.tolist(),scenario=m.predict_pd(scenarios).tolist(),threshold=m.threshold)
    except (ValueError,TypeError,KeyError) as e: return jsonify(error=str(e)),400
@app.get('/api/sample')
def sample():
    return Response('person_age,person_income,person_home_ownership,person_emp_length,loan_intent,loan_grade,loan_amnt,loan_int_rate,cb_person_default_on_file,cb_person_cred_hist_length\n27,55000,RENT,4,PERSONAL,B,9000,10.9,N,4\n35,90000,MORTGAGE,10,HOMEIMPROVEMENT,A,7000,7.5,N,9\n',mimetype='text/csv',headers={'Content-Disposition':'attachment; filename=credit_template.csv'})
@app.post('/api/batch')
def batch():
    try:
        d=pd.read_csv(request.files['file']);
        if not 0<len(d)<=10000: raise ValueError('Upload 1–10,000 rows')
        d=validate(d); m=model(); p=m.predict_pd(d); d['default_probability']=(p*100).round(2); d['risk_band']=[m.decision(x)[1] for x in p]; d['decision']=[m.decision(x)[0] for x in p]; return Response(d.to_json(orient='records'),mimetype='application/json')
    except (ValueError,KeyError,TypeError) as e: return jsonify(error=str(e)),400
if __name__ == "__main__":
    import os
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8000))
    )
