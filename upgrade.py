from pathlib import Path
p=Path('ocr_engine.py')
s=p.read_text(encoding='utf-8')
if 'def run_ocr_v2(' not in s:
    s=s.replace('def run_ocr(image):','def run_ocr_v2(image):')
    s+='''\n\ndef run_ocr(image):
    import cv2
    start = time.perf_counter()
    result = run_ocr_v2(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = min(1.0, 2400 / max(h, w))
    if scale < 1:
        gray = cv2.resize(gray, (max(1,int(w*scale)), max(1,int(h*scale))), interpolation=cv2.INTER_AREA)
    def rank(words):
        chars = sum(len(w['text']) for w in words)
        return calculate_ocr_score(words) * np.log1p(chars)
    best = rank(result['words'])
    for psm in (11, 6):
        words = extract_words(gray, psm)
        score = rank(words)
        result['experiments'].append(dict(variant='original', psm=psm, score=round(calculate_ocr_score(words),4), word_count=len(words)))
        if score > best:
            best = score
            lines = reconstruct_lines(words, gray.shape)
            result.update(image=gray, words=words, lines=lines, text='\\n'.join(l['text'] for l in lines), selected_variant='original', selected_psm=psm, ocr_score=round(calculate_ocr_score(words),4), word_count=len(words), line_count=len(lines))
        if psm == 11 and len(words) >= 40 and calculate_ocr_score(words) >= .85:
            break
    result['runtime_seconds'] = round(time.perf_counter()-start,3)
    return result
'''
    p.write_text(s,encoding='utf-8')
p=Path('app.py'); s=p.read_text(encoding='utf-8').replace('V2.0','V3.0').replace('Intelligence V2','Intelligence V3'); p.write_text(s,encoding='utf-8')
print('V3 OCR fallback installed')
