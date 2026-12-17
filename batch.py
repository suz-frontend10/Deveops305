"""Validated CSV reading and spreadsheet-safe exports."""
import io
import pandas as pd
from predict import predict_messages

def read_csv(payload):
    if len(payload) > 5_000_000:
        raise ValueError('This file exceeds the 5 MB limit.')
    frame = pd.read_csv(io.BytesIO(payload),encoding='utf-8',dtype=str,keep_default_na=False,nrows=5001)
    if len(frame)>5000 or frame.empty:
        raise ValueError('Use a CSV with between 1 and 5,000 rows.')
    return frame

def check_csv(frame, column, model, vectorizer):
    if frame[column].str.len().gt(10000).any():
        raise ValueError('Each message must contain at most 10,000 characters.')
    output = pd.DataFrame(predict_messages(frame[column].tolist(),model,vectorizer))
    output.insert(0,'csv_row',range(2,len(output)+2))
    output['confidence_percent'] = (pd.to_numeric(output.pop('confidence'))*100).round(2)
    return output

def export_csv(output):
    safe = output.copy()
    safe['message'] = safe.message.map(lambda s: "'"+s if s.lstrip().startswith(('=','+','-','@','\t','\r')) else s)
    return safe.to_csv(index=False).encode('utf-8-sig')
