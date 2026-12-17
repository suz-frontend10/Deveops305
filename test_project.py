"""Run with python -m unittest -v test_project.py from the project folder."""
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from streamlit.testing.v1 import AppTest
from preprocessing import preprocess
from predict import load_artifacts, predict_messages
from batch import read_csv, check_csv, export_csv

ROOT = Path(__file__).resolve().parent
class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model,cls.vectorizer,cls.metrics = load_artifacts()
    def test_disjoint_splits(self):
        data = pd.read_csv(ROOT/'reports/split_manifest.csv')
        keys = {s:set(d.message.map(preprocess)) for s,d in data.groupby('split')}
        self.assertFalse(keys['train'] & keys['test'])
        self.assertFalse(keys['calibration'] & keys['test'])
        self.assertFalse(keys['train'] & keys['calibration'])
    def test_saved_artifacts_reproduce_test_results(self):
        data = pd.read_csv(ROOT/'reports/test_predictions.csv')
        results = predict_messages(data.message.tolist(),self.model,self.vectorizer)
        x = self.vectorizer.transform(data.message.map(preprocess))
        raw_prob = self.model.predict_proba(x)[:,1]
        self.assertEqual(confusion_matrix(data.label,raw_prob>=.5).tolist(),self.metrics['confusion_matrix'])
        np.testing.assert_allclose(raw_prob,data.spam_probability)
        supported = [i for i,r in enumerate(results) if r['confidence'] is not None]
        self.assertEqual(len(supported),self.metrics['ui_classified_test_messages'])
        np.testing.assert_allclose([results[i]['spam_probability'] for i in supported],raw_prob[supported])
    def test_unsupported_input(self):
        results = predict_messages(['','   ','🦄🦄','zzzzxxyyqqqq'],self.model,self.vectorizer)
        self.assertTrue(all(r['label']=='UNABLE TO CLASSIFY' for r in results))
    def test_batch_and_export(self):
        data = read_csv(b'Message,other\n"Meet me at lunch",a\n"",b\n"=SUM(1+1)",c\n')
        result = check_csv(data,'Message',self.model,self.vectorizer)
        self.assertEqual(len(result),3)
        self.assertEqual(result.label[1],'UNABLE TO CLASSIFY')
        exported = export_csv(result).decode('utf-8-sig')
        self.assertIn("'=SUM",exported)
    def test_batch_limits(self):
        with self.assertRaises(ValueError):read_csv(b'x'*5_000_001)
        with self.assertRaises(ValueError):read_csv(b'Message\n'+b'hi\n'*5001)
        with self.assertRaises(ValueError):check_csv(pd.DataFrame({'Message':['x'*10001]}),'Message',self.model,self.vectorizer)
    def test_streamlit_flow(self):
        app = AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual([t.label for t in app.tabs], ['Check a message','Batch inspection'])
        visible = ' '.join(m.value for m in app.markdown)
        for word in ['TF-IDF','SVM','calibration','Model notes','training']:
            self.assertNotIn(word, visible)
        app.button(key='check').click().run()
        self.assertTrue(app.warning)
        app.button(key='example_Prize offer').click().run()
        app.button(key='check').click().run()
        self.assertEqual(app.session_state['last_result']['label'],'SPAM')
        app.button(key='example_Lunch plans').click().run()
        app.button(key='check').click().run()
        self.assertEqual(app.session_state['last_result']['label'],'NOT SPAM')
        self.assertEqual(len(app.session_state['ledger']),2)
        app.text_area[0].set_value('<script>alert(1)</script>').run()
        self.assertFalse(any('class="confidence"' in m.value for m in app.markdown))
        app.button(key='check').click().run()
        self.assertTrue(any('&lt;script&gt;' in m.value for m in app.markdown))
        for _ in range(11):app.button(key='check').click().run()
        self.assertEqual(len(app.session_state['ledger']),10)
        app.button(key='clear').click().run()
        self.assertEqual(len(app.session_state['ledger']),0)
        self.assertFalse(app.exception)

if __name__=='__main__':unittest.main()
