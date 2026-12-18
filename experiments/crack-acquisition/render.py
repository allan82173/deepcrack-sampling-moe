from pathlib import Path
import json
base=Path(__file__).resolve().parent
s=(base/'report_template.html').read_text()
pri=json.loads((base/'summary-29.json').read_text());full=json.loads((base/'summary-full-29.json').read_text())
row1=[];row2=[]
def ci(arm):return f"{arm['gain']:+.2f} [{arm['ci'][0]:+.2f}, {arm['ci'][1]:+.2f}]"
for key,title in [('Edmonton','Edmonton'),('GAPs','GAPs384')]:
    a=pri[key];f=full[key]
    row1.append('<tr><td>'+title+'</td>'+''.join(f"<td>{a[k]['thin']:.2f}%</td>" for k in ['random','coverage','uncertainty','joint'])+'<td>'+ci(a['joint'])+'</td></tr>')
    row2.append('<tr><td>'+title+f"</td><td>{f['random']['thin']:.2f}%</td><td>"+ci(f['joint'])+'</td><td>'+ci(f['whole_joint'])+'</td></tr>')
s=s.replace('PRIMARY_ROWS',''.join(row1)).replace('FULL_ROWS',''.join(row2))
s=s.replace('HEADLINE','무작위 5장을 일관되게 이기는 규칙은 입증되지 않았다. 두 신규 도로 자료에서 주 규칙의 이득은 +0.02%p와 +1.53%p였다. 다만 같은 후보군에서도 선택한 5장에 따라 재현율은 달라졌다. GAPs384에서는 네 후보 풀 각각에서 무작위 16세트의 최고·최저 차이가 5.28~9.51%p였다. <b>5장의 선택이 성능을 바꿀 수 있다는 것과, 라벨 없이 그 5장을 알아볼 수 있다는 것은 별개다.</b>')
s=s.replace('FULLTEXT',Path('full-interpretation.txt').read_text().strip())
s=s.replace('VERDICT','출발 모델의 학습 상태가 현장 라벨의 추정 가치를 바꿀 수 있다는 앞선 결론은 남는다. 이번에는 “노면 다양성과 두 모델의 불일치를 결합해 고르면 새로운 도로에서도 무작위보다 잘 배운다”는 가설을 검증했고, 일반적으로 쓸 선택법을 입증하지 못했다. 이 조건에서 균열 학습에 유익한 사진의 대용 지표로 모델 간 불일치를 채택할 근거는 부족하다.')
(base/'selection-report.html').write_text(s)
