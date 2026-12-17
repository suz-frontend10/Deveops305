"""Message Atelier: a spacious, bold message-checking interface."""
from datetime import datetime
from html import escape
from pathlib import Path
import hashlib
import pandas as pd
import streamlit as st
from predict import load_artifacts, predict_messages
from batch import read_csv, check_csv, export_csv

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Message Atelier | Check your messages', page_icon='✳', layout='wide')
st.markdown('<style>'+(ROOT/'styles.css').read_text()+'</style>', unsafe_allow_html=True)

@st.cache_resource
def resources():
    model, vectorizer, _ = load_artifacts()
    return model, vectorizer

try:
    model, vectorizer = resources()
except (FileNotFoundError, ValueError, ImportError):
    st.error('Message checking is temporarily unavailable. Please contact the app owner.')
    st.stop()

for key, value in [('ledger',[]),('message',''),('last_result',None),('batch_result',None),('batch_key',None)]:
    st.session_state.setdefault(key,value)

st.markdown('''<div class="masthead"><span class="brand">✳ MESSAGE ATELIER</span><span class="mast-note">LESS NOISE. MORE CLARITY.</span></div>
<header class="hero"><div><span class="kicker">YOUR INBOX, WITH A SECOND OPINION</span><h1>BIG ON CLARITY.<br><span>SMALL ON SPAM.</span></h1><p>Questionable message? Give it a quick check before your next move.</p></div><div class="hero-art" aria-hidden="true"><svg class="message-illustration" viewBox="0 0 360 300" xmlns="http://www.w3.org/2000/svg"><defs><pattern id="atelier-dots" width="13" height="13" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1.1" fill="currentColor" opacity=".24"/></pattern></defs><rect x="28" y="38" width="292" height="230" fill="url(#atelier-dots)"/><g class="mail-stack"><path d="M65 91 L290 72 L306 235 L81 254 Z" fill="var(--ink)"/><path d="M53 80 L278 61 L294 224 L69 243 Z" fill="var(--lime)" stroke="currentColor" stroke-width="3"/><g transform="rotate(-5 170 155)"><rect x="70" y="90" width="218" height="143" fill="var(--ink)"/><rect x="60" y="80" width="218" height="143" fill="var(--white)" stroke="currentColor" stroke-width="3"/><path d="M62 83 L169 162 L276 83 M62 220 L133 138 M276 220 L205 138" fill="none" stroke="currentColor" stroke-width="3"/></g></g><g class="check-sticker"><path d="M267 129 L280 137 L295 133 L300 148 L314 154 L308 169 L313 183 L298 191 L293 206 L277 202 L264 211 L253 199 L238 197 L239 180 L229 169 L239 156 L239 140 L256 139 Z" fill="var(--ink)" transform="translate(4 5)"/><path d="M267 129 L280 137 L295 133 L300 148 L314 154 L308 169 L313 183 L298 191 L293 206 L277 202 L264 211 L253 199 L238 197 L239 180 L229 169 L239 156 L239 140 L256 139 Z" fill="var(--lime)" stroke="currentColor" stroke-width="3"/><path d="M252 169 L265 182 L288 156" fill="none" stroke="currentColor" stroke-width="6"/></g><g transform="rotate(8 94 48)"><rect x="25" y="28" width="148" height="38" fill="var(--ink)"/><rect x="20" y="23" width="148" height="38" fill="var(--white)" stroke="currentColor" stroke-width="3"/><text x="94" y="48" text-anchor="middle" font-family="Arial, sans-serif" font-weight="900" font-size="14" fill="currentColor">CHECK THE VIBE.</text></g><path d="M303 29 L307 44 L322 48 L307 52 L303 67 L299 52 L284 48 L299 44 Z" fill="var(--lime)" stroke="currentColor" stroke-width="2"/><path d="M28 188 L31 199 L42 202 L31 205 L28 216 L25 205 L14 202 L25 199 Z" fill="currentColor"/><path d="M158 268 C193 286 236 282 261 258 M252 259 L264 254 L262 267" fill="none" stroke="currentColor" stroke-width="3"/></svg><span class="art-caption">LESS GUESSWORK. MORE CLARITY.</span></div></header>''',unsafe_allow_html=True)
check_tab, batch_tab = st.tabs(['Check a message','Batch inspection'])

with check_tab:
    st.markdown('<div class="section-intro"><span class="number">01</span><div><h2>LET’S TAKE A LOOK.</h2><p>A message goes in. A clear assessment comes out.</p></div></div>',unsafe_allow_html=True)
    left,right = st.columns([1.45,1],gap='large')
    with left:
        with st.container(border=True):
            st.markdown('<div class="panel-label">YOUR MESSAGE</div>',unsafe_allow_html=True)
            st.text_area('Message to inspect',key='message',height=230,max_chars=10000,label_visibility='collapsed',placeholder='Paste or type your message here…')
            if st.button('Check Message →',key='check',type='primary',width='stretch'):
                if not st.session_state.message.strip():
                    st.session_state.last_result=None
                    st.warning('Please enter a message first.')
                else:
                    result=predict_messages([st.session_state.message],model,vectorizer)[0]
                    result['time']=datetime.now().strftime('%H:%M')
                    st.session_state.last_result=result
                    st.session_state.ledger=[result]+st.session_state.ledger[:9]
            st.markdown('<div class="example-label">OR START WITH AN EXAMPLE</div>',unsafe_allow_html=True)
            examples={
                'Prize offer':'Congratulations! You have won a £1000 cash prize! Call 09061701461 now to claim your reward.',
                'Lunch plans':'Hey, are we still meeting for lunch tomorrow? Let me know when you are free.',
                'Delivery update':'Your parcel is arriving today. Please keep your phone available for the delivery.'}
            def choose_example(value):
                st.session_state.message=value
                st.session_state.last_result=None
            for col,(label,value) in zip(st.columns(3,gap='small'),examples.items()):
                col.button(label,key='example_'+label,on_click=choose_example,args=(value,),width='stretch')
    with right:
        result=st.session_state.last_result
        if result and result['message']==st.session_state.message:
            if result['confidence'] is None:
                st.markdown('<section class="result unsure" role="status"><span class="panel-label">YOUR RESULT</span><div class="result-symbol">?</div><h3>NEEDS ANOTHER LOOK.</h3><p>We couldn’t assess this message. Try a complete English message.</p></section>',unsafe_allow_html=True)
            else:
                spam=result['label']=='SPAM'
                icon='⚠' if spam else '✓'
                advice='Looks like an unwanted message. Pause before opening links or replying.' if spam else 'Looks like an ordinary message. Verify any unexpected requests.'
                st.markdown(f'<section class="result {"spam" if spam else "ham"}" role="status" aria-live="polite"><span class="panel-label">YOUR RESULT</span><div class="result-symbol">{icon}</div><h3>{result["label"]}</h3><p>{advice}</p><div class="confidence"><strong>{result["confidence"]:.1%}</strong><span>CONFIDENCE</span></div></section>',unsafe_allow_html=True)
        else:
            st.markdown('<section class="result empty"><span class="panel-label">YOUR RESULT</span><div class="result-symbol empty-art" aria-hidden="true"><svg viewBox="0 0 120 90" xmlns="http://www.w3.org/2000/svg"><path d="M16 14 H88 V63 H52 L33 79 V63 H16 Z" fill="var(--lime)"/><path d="M11 9 H83 V58 H47 L28 74 V58 H11 Z" fill="var(--ink)" stroke="var(--lime)" stroke-width="3"/><path d="M27 27 H66 M27 40 H53 M91 7 L94 18 L105 21 L94 24 L91 35 L88 24 L77 21 L88 18 Z" fill="none" stroke="var(--lime)" stroke-width="3"/></svg></div><h3>READY WHEN<br>YOU ARE.</h3><p>Add a message and hit Check Message. Your assessment will appear here.</p></section>',unsafe_allow_html=True)
        st.caption('A helpful second opinion. Always verify unexpected links, payments or requests for personal details.')
    st.markdown('<div class="history-head"><h2><span class="heading-spark" aria-hidden="true">✳</span> RECENT CHECKS</h2><span>YOUR LAST 10 MESSAGES</span></div>',unsafe_allow_html=True)
    if not st.session_state.ledger:
        st.markdown('<div class="history-empty">A clean slate. Messages you check will appear here.</div>',unsafe_allow_html=True)
    else:
        for entry in st.session_state.ledger:
            symbol='⚠' if entry['label']=='SPAM' else ('✓' if entry['label']=='NOT SPAM' else '?')
            label=entry['label'] if entry['confidence'] is not None else 'UNABLE TO CLASSIFY'
            st.markdown(f'<div class="ledger-row"><span class="time">{entry["time"]}</span><span class="message">{escape(entry["message"][:180])}</span><span class="ledger-verdict">{symbol} {label}</span></div>',unsafe_allow_html=True)
        if st.button('Clear history',key='clear'):
            st.session_state.ledger=[]
            st.session_state.last_result=None
            st.rerun()
    st.caption('History lasts for this session only.')

with batch_tab:
    st.markdown('<div class="section-intro"><span class="number">02</span><div><h2>MORE MESSAGES. ONE CHECK.</h2><p>Upload a CSV, choose the message column, and download your results.</p></div></div>',unsafe_allow_html=True)
    upload_col,guide_col=st.columns([1.45,1],gap='large')
    with upload_col:
        with st.container(border=True):
            st.markdown('<div class="panel-label">YOUR MESSAGE FILE</div>',unsafe_allow_html=True)
            uploaded=st.file_uploader('Choose a CSV file',type=['csv'])
            st.caption('CSV files · Up to 5 MB · Up to 5,000 messages')
            if uploaded is not None:
                try:
                    payload=uploaded.getvalue()
                    frame=read_csv(payload)
                    column=st.selectbox('Which column contains your messages?',frame.columns,index=next((i for i,c in enumerate(frame.columns) if c.lower() in ['message','text','sms']),0))
                    batch_key=(hashlib.sha256(payload).hexdigest(),column)
                    if st.session_state.batch_key!=batch_key:
                        st.session_state.batch_result=None
                        st.session_state.batch_key=batch_key
                    st.caption(f'{len(frame):,} messages ready to check.')
                    if st.button('Check CSV →',key='batch_check',type='primary',width='stretch'):
                        st.session_state.batch_result=check_csv(frame,column,model,vectorizer)
                except (ValueError,UnicodeError,pd.errors.ParserError,pd.errors.EmptyDataError) as exc:
                    st.session_state.batch_result=None
                    st.error(str(exc))
            else:
                st.session_state.batch_result=None
                st.session_state.batch_key=None
    with guide_col:
        st.markdown('<aside class="batch-guide"><span class="panel-label">THREE SIMPLE STEPS</span><div><b>01</b><p>Upload your CSV.<small>One message per row.</small></p></div><div><b>02</b><p>Choose your column.<small>Select the one containing message text.</small></p></div><div><b>03</b><p>Check and download.<small>Take your results with you.</small></p></div></aside>',unsafe_allow_html=True)
    output=st.session_state.batch_result
    if output is not None:
        st.markdown('<div class="history-head"><h2>YOUR RESULTS</h2></div>',unsafe_allow_html=True)
        display=output[['csv_row','message','label','confidence_percent']].rename(columns={'csv_row':'CSV row','message':'Message','label':'Result','confidence_percent':'Confidence (%)'})
        st.dataframe(display,width='stretch',hide_index=True)
        st.download_button('Download results ↓',export_csv(output),'checked_messages.csv','text/csv',on_click='ignore')

st.markdown('<footer class="footer"><b>✳ MESSAGE ATELIER</b><span>CHECK FIRST. DECIDE NEXT.</span></footer>',unsafe_allow_html=True)
