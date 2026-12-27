# bunny-flat-girl

정면 일러스트 한 장([`원본.png`](원본.png))을 눈·입·머리카락·옷자락이 따로 움직이는 2.5D 인형으로 만든 작품입니다.

![대기 동작](preview.webp)

## 열어 보기

[`viewer.html`](viewer.html)을 내려받아 브라우저로 엽니다. 파일 하나로 돌아가며 설치할 것이 없습니다.

| 조작 | 동작 |
|---|---|
| `1`–`9`, `0` | 표정 10종 |
| `Space` | 말하기 |
| `S` | 정적 모드 |
| `M` | 메시 보기 |
| `H` | 화면 UI 숨기기 |
| 드래그 · 휠 | 이동 · 확대 |

## Live2D Cubism 모델

[`out/bunny-flat-girl_cubism.zip`](out/bunny-flat-girl_cubism.zip)에 같은 인형을 Cubism 형식으로 담았습니다. 진입 파일은 `bunny-flat-girl.model3.json`이며 `.moc3`, 4096 텍스처, 물리 설정, 표정 10개가 들어 있습니다.

## 표정

![표정 10종](out/emotions.png)

## 구성

| 경로 | 내용 |
|---|---|
| `viewer.html` · `editor.html` | 감상용 · 편집용 단일 페이지 |
| `model/` | 메시·변형 데이터(`model.json`), 텍스처 아틀라스, 배경 |
| `sheets/` | 파츠 분리·표정 생성 시트 |
| `parts/` | 쉬는 자세 합성본 |
| `ref/` | 참조 이미지와 검사 스크립트 |
| `out/` | 동작 영상, 비교 이미지, Cubism 패키지, 검사 결과(`qa/`) |
| [`보고.md`](보고.md) | 품질 측정 보고 |
