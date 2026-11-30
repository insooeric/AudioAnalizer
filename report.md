# AudioAnalizer 최적화 분석 보고서: 알고리즘 분석과 최적화 계획

- 작성: 2026-11-19. 대상: 2026-11-18 시점의 작업 트리(최적화 캠페인의 arm new20 코드. 단 `src/audioanalizer/text/numbers.py`는 2026-11-18 02:25에 다른 세션이 갈리시아어 숫자 규칙을 추가해 348 → 493줄이 됐고, 그 추가분(약 340-460행)은 이번 정독 범위에 들지 않았을 수 있다).
- 성격: **분석과 계획만**. 코드는 한 줄도 바꾸지 않았고, MSI는 쓰지 않았고, 모델을 올리는 측정도 하지 않았다.
- 원칙: 어느 면에서도 잃는 것이 없어야 한다(2.3절). 출력이 바뀔 수 있는 제안은 전부 "조건부"로 따로 뺐다.

## 0. 읽는 법

| 장 | 내용 |
|---|---|
| 1 | 요약: 결론, 작업 묶음, 탈락한 제안, 찾은 버그 |
| 2 | 범위, 방법, 무손실 규칙, 라벨 정의 |
| 3 | 현재 시간·메모리 예산(실측)과 노트북 프로파일 |
| 4 | 이미 한 것과 버린 것(2026-11-16/17 캠페인) |
| 5 | 횡단 분석: 임계 경로, 모델 수명 주기와 VRAM, 스테이지 간 중복, 메모리 |
| 6 | 영역별 알고리즘 분석과 후보 369건 전부(영역마다: 분석 → 요약표 → 상세 → 조건부 → 기각·중복) |
| 7 | 실행 로드맵과 우선순위 표(P0 / P1 / 조건부) |
| 8 | 검증 프로토콜: 무손실을 증명하는 절차, 하니스에 추가할 항목 |
| 부록 | A 정적 분석으로 확정하지 못한 것 / B 선행 기록 때문에 뺀 아이디어 / C 분석가별 정독 범위 |

- 후보 ID의 앞 글자는 낸 분석가다: STA·STB(`stt.py`), SMW·SML(`stt_models.py`), SPK(speaker_stt·align), DIA, VAD, ECA, RUN, LDI, VQP, DSP, TXM, TXL, EVI, MED, FTS, DEV, 그리고 렌즈 LCP(임계 경로), LGP(GPU 수명 주기), LXS(중복 계산), LME(메모리), LOS(OS·하드웨어).
- 항목마다 "검증 판정"과 "2차 의견" 줄이 있으면 그 내용이 분석가의 원문보다 우선한다. 검증자가 위치·이득·등급을 교정한 경우가 많다.
- "검증 미완" 표시가 붙은 항목은 분석가의 주장 그대로다(2.2절 4번).
- 같은 변경을 서로 다른 영역의 분석가가 낸 경우 자동 병합되지 않았다. 1.3절의 작업 묶음이 그것들을 하나로 묶은 것이다.

## 1. 요약

### 1.1 규모와 결과

분석가 23명이 발견 369건을 냈고, 그중 211건을 검증자가 코드와 대조했으며(영향 S·A로 남은 46건은 2차 의견까지), 결과는 다음과 같다.

| 영역 (6장 절) | 합계 | 채택 후보 | 검증 미완 | 조건부(E3) | 기각 | 중복 | P0 | P1 | P2 | P3 |
|---|---|---|---|---|---|---|---|---|---|---|
| 6.1 오케스트레이션 · Context 헬퍼 · 설정 · CLI · assemble · 스키마 | 28 | 15 | 0 | 0 | 3 | 10 | 2 | 6 | 6 | 1 |
| 6.2 프로세스 시작 · import · 모델 로딩 인프라 | 17 | 14 | 0 | 0 | 3 | 0 | 5 | 4 | 5 | 0 |
| 6.3 ingest · 미디어 디코딩 · VAD | 37 | 26 | 0 | 4 | 4 | 3 | 3 | 4 | 17 | 2 |
| 6.4 dsp.py · audio_quality | 19 | 16 | 0 | 1 | 0 | 2 | 5 | 5 | 6 | 0 |
| 6.5 화자 분리 (diarization) | 22 | 12 | 7 | 1 | 1 | 1 | 4 | 5 | 8 | 2 |
| 6.6 ECAPA 포팅 · 언어 식별 | 19 | 8 | 8 | 1 | 0 | 2 | 1 | 3 | 12 | 0 |
| 6.7 STT 라우팅 스테이지 (stt.py) | 38 | 10 | 19 | 1 | 4 | 4 | 2 | 6 | 17 | 4 |
| 6.8 STT 모델 래퍼 (stt_models.py) | 38 | 16 | 14 | 3 | 3 | 2 | 5 | 4 | 20 | 1 |
| 6.9 speaker_stt (DiCoW) · align | 18 | 5 | 8 | 2 | 1 | 2 | 1 | 3 | 9 | 0 |
| 6.10 운율 (prosody) · 음성 품질 (voice_quality) | 20 | 10 | 8 | 1 | 0 | 1 | 3 | 1 | 13 | 1 |
| 6.11 오디오 이벤트 · 웃음 검출 · 상호작용 · 주 화자 | 17 | 4 | 11 | 0 | 1 | 1 | 3 | 1 | 11 | 0 |
| 6.12 text_metrics · 텍스트 라이브러리 | 36 | 6 | 23 | 0 | 1 | 6 | 1 | 2 | 26 | 0 |
| 6.13 개발 루프 (벤치 · 평가 · 파인튜닝 스크립트 · 테스트 · A/B 하니스) | 45 | 0 | 45 | 0 | 0 | 0 | 7 | 22 | 14 | 2 |
| 6.14 OS · 하드웨어 · 런타임 설정 | 15 | 0 | 15 | 0 | 0 | 0 | 5 | 3 | 6 | 1 |
| **합계** | **369** | 142 | 158 | 14 | 21 | 34 | 47 | 69 | 170 | 14 |

- 채택 후보 142건은 검증을 통과한 것, 조건부 14건은 출력이 바뀔 수 있어 A/B 증명이 있어야 하는 것(E3), 기각 21건은 검증에서 탈락한 것, 중복 34건은 같은 영역 안에서 병합된 것, 검증 미완 158건은 사용 한도 때문에 검증하지 못한 것이다(파이프라인 영역의 영향 C 98건, 개발 루프 45건, OS·하드웨어 15건).
- 우선순위는 기계적으로 붙였다(2.4절). P0 47건 중 12건, P1 69건 중 25건은 검증 미완 영역(개발 루프, OS·하드웨어)의 것이다.

### 1.2 결론

1. **측정된 quick 6항목에서 무손실로 더 줄일 수 있는 벽시계는 작다.** 5분 회의(75 s) 기준으로 검증을 통과한 것을 다 더해도 약 1-3 s(1-4 %)다. 내역은 전방 GC 정지 0.45-0.65 s(RUN-02), 꼬리의 AST·Laya 스케줄 조정 -1.3 ~ +0.4 s(EVI-02)와 0-1.0 s(LCP-04: 둘 다 측정해야 부호를 안다), 프로세스 종료 비용 1 s 미만(미측정), 나머지는 각 0.3 s 이하다. 캠페인이 큰 것을 이미 가져갔고(902 → 307 s), 실행의 80 %인 STT에 대한 큰 제안들은 검증에서 기각되거나 조건부가 됐다.
2. **남은 큰 가치는 지금까지의 A/B가 한 번도 보지 않은 곳에 있다.**
   - 긴 파일(30-100분): 길이에 대해 초선형인 항이 여럿 남아 있고(아래 3번), 전방의 겹침(RUN-01: 100분에 23-41 s 추정)과 디코드 파이프라인(MED-01: 48 kHz stereo 100분 mp3에 10-25 s 추정)이 있다.
   - 여러 파일 연속 처리: 한 프로세스에서 이어 돌리면 둘째 파일부터 파일당 8.6-8.9 s(회의의 11-12 %)가 빠진다(LDI-01 = LCP-01). 단일 파일 실행은 0이다.
   - 특정 입력: 정렬기 비대상 언어만 있는 파일 -0.7~1.4 s(STB-01 = SML-04), model-free 60 s 이상 실행의 자식 프로세스 기동 1.0-1.75 s 제거(LCP-02), cold run의 모델 파일 read-ahead 2-5 s(LGP-07, 가정에 의존), 영상 입력의 MF 경로(MED-02).
   - 메모리 peak: 전체 파일 float64 사본들(100분에 개당 768 MB), decode 시 2배 peak, STT 내내 살아 있는 자식 프로세스, pinned buffer 96 MB, 전방 모델의 CUDA 잔류 85-118 MB.
3. **긴 파일에서만 드러나는 초선형 항이 확인됐다.** `align`의 화자 배정 O(단어 x 세그먼트)(노트북 실측: 오디오 3배에 시간 8.7배), `_prolongations`의 화자 단어 수 2차(100분 독백 2-4 s), `plan_chunks`의 전수 스캔 셋, `interaction`의 겹침 탐색, text_metrics의 `subtract_spans` 반복 호출. 전부 E0-E1이고 공수 XS-S다. quick suite에서는 0이라 지금 하니스로는 이득도 회귀도 보이지 않는다.
4. **STT의 남은 레버는 거의 전부 조건부(E3)다.** Granite 4행 step 0.6-0.8 s(SML-03 / LGP-06), 먼저 끝난 행에 다음 prompt 채우기 1.6 s 이하(SML-02), DiCoW encoder 입력 절단 0-1.5 s(SPK-02: 검증자는 통과 가능성을 낮게 봤다), 같은 frame 수끼리의 언어 ID 배치 100분에 13-18 s(ECA-06). 출력이 바뀔 수 있으므로 A/B 합격 규칙으로만 채택할 수 있다.
5. **가장 큰 리스크는 측정의 공백이다.** full suite A/B의 결과가 아직 없고(기준선 `opt-base-full`은 2026-11-17 23:51에 끝났고 new20 쪽 `opt-new20-full`은 2026-11-18 02:19에 큐에 들어갔다), 긴 파일·CPU 전용·model-free·cold start·다중 파일은 한 번도 재지 않았다. 위 2-3번의 수치는 대부분 외삽이다. 그래서 로드맵의 첫 단계는 코드가 아니라 하니스다(7.1절, 8.3절).
6. **속도와 무관하게 고칠 것 21건을 찾았다**(1.5절): 결정성(문자열 hash seed에 따라 합산 순서와 동률 처리가 달라지는 곳 3건), 프로세스 전역 상태 상속(TF32, default dtype), run 사이에 남는 상태, 재개 로직 등이다.

### 1.3 작업 묶음

서로 다른 분석가가 낸 같은 변경을 하나로 묶고, 검증자의 재추정 값을 적었다. "="는 같은 변경, "+"는 함께 해야 하는 것이다.

| # | 작업 묶음 | 관련 ID | 검증된 기대 효과 | 정확성 | 공수 |
|---|---|---|---|---|---|
| W1 | align 화자 배정의 색인화(초선형 제거) | SPK-01 = LXS-01, DIA-03, SPK-04, SPK-05, SPK-06 | quick 0. 60분 model-free align 약 1.8-2.5 s → 0.05 s 이하. 100분 비영어 회의 9-18 s 추정(미측정) | E0-E1 | S-M |
| W2 | 텍스트·라우팅의 2차 항 | TXM-01, TXM-02, LXS-03, STB-03, EVI-04 | 100분 독백 `_prolongations` 2-4 s, `plan_chunks` 100분에 1.5 s 이상. quick 0 | E0-E1 | XS-S |
| W3 | 전체 파일 float64 사본과 중복 버퍼 제거 | DSP-02 = LME-01, VQP-03, DSP-04, DSP-01, MED-03, LME-11 | 사본 하나당 8n byte(100분 768 MB). decode peak 절반(100분 mono 768 → 384 MB). hum Welch 임시 393 MB | E0-E1 | S-M |
| W4 | 자식 프로세스 손질 | LCP-02 = LDI-04 = VQP-01, RUN-03 = VQP-02 | model-free 60 s 이상 실행에서 child 기동 1.0-1.75 s와 pipe 전송 제거. GPU 실행에서 child가 STT 내내 쥐던 메모리(5분 약 130 MB, 100분 약 0.5 GB) 조기 반환 | E0 | XS-S |
| W5 | 전방 GC 정지와 종료 비용 | RUN-02 = LDI-03, LME-07, LME-08, RUN-06 = LDI-06 | 실행당 0.45-0.65 s. 종료 teardown은 1 s 미만(미측정) | E0 | S |
| W6 | 상주 메모리 절감 | SML-05 = LME-05, LGP-02 = LME-06 = ECA-03, SML-01, SMW-02 | pinned RAM -96 MB. peak CUDA -85~118 MB(추정). step cache -47~84 MB. cross K/V 중복 246 MB | E0-E1 | XS-M |
| W7 | 불필요한 load 제거 | STB-01 = SML-04, LDI-10 = LGP-10 = STA-06 | 정렬기 비대상 언어 파일 -0.7~1.4 s(정렬기 load: run 안 타이머 0.68 s, 단독 1.38 s). Whisper 재load당 0.1-0.15 s | E0-E1 | XS-S |
| W8 | 꼬리(AST·Laya) 스케줄 | EVI-02, EVI-01, LCP-04 | EVI-02: -1.3 ~ +0.4 s. LCP-04: 0-1.0 s. EVI-01: 상한 1.6 s이나 실효 불확실. 재고 나서 결정 | E0-E1 | S-M |
| W9 | 미디어 디코드 | MED-01, MED-02, MED-07, DSP-03, MED-06, MED-08 | 48 kHz stereo 100분 mp3에 10-25 s(미측정). true peak 2.0-2.3 s / 오디오 시간. quick 0 | E0-E1 | S-M |
| W10 | 여러 파일 배치 모드 | LDI-01 = LCP-01 + LDI-02, LGP-01, LME-04 | 둘째 파일부터 파일당 8.6-8.9 s. 단일 파일 0. 꼬리 모델 잔류 해제(LDI-02) 없이는 peak CUDA 규칙 위반 | E1 | M-L |
| W11 | 긴 파일 전방 겹침 | RUN-01 + RUN-15 | 100분에 23-41 s 추정, 손익분기 약 26분. 5분 파일 0. TF32 가드 필수 | E1 | L |
| W12 | cold run read-ahead, 재분석 캐시 | LGP-07, DIA-04 | cold 2-5 s(디스크 속도 가정). 같은 파일 재분석 시 화자 분리 구간 생략 | E0-E1 | M |
| W13 | STT 미세 조정 | STA-03 = STB-02 = LGP-04, SMW-01, SMW-12, STA-05, STB-04, SMW-09, LGP-11, LGP-13 | 해당 파일 -1.2~1.4 s(STA-03). pass당 15-30 ms(SMW-01). 나머지는 상한 0.1-0.9 s이고 대부분 측정 필요 | E0-E1 | S-L |
| W14 | model-free 화자 분리 | DIA-05, DIA-06, DIA-12 | 60분 `_window_features` 10.5 s 중 수 초 | E0-E1 | XS-M |
| W15 | pyannote 추론의 in-house 포팅 | DIA-01 | import 사슬 7.8 s가 상한. 재설계 수준의 공수와 E1 증명 부담 | E1 | XL |

운영 쪽(검증 미완): 실행 전 GPU 열·클럭·경쟁 작업 점검과 기록(LOS-01: README의 12분 대 4.9분 차이를 피함), 벤치의 GPU 클럭·온도 기록(LOS-03), 공유 메모리 spill 감지(LOS-04), 원격 실행 스크립트의 SSH 연결 수 축소(LOS-05 = LDI-11).

### 1.4 검증에서 탈락한 주요 제안

상세 사유는 6장 각 영역의 "기각·중복" 절에 있다.

- **SPK-03** DiCoW가 교체할 영어 세그먼트의 forced alignment 생략: 1차 단어의 시간이 `borrow_format` / `join_letters`에 쓰이므로 손실 확실.
- **SMW-04** Whisper chunk 2개를 묶는 beam search(로그 실마리 3번의 재도전): 2차 의견에서 불허.
- **SMW-05**, **SMW-10** fallback ladder의 일괄 sampling, DiCoW의 score·timing pass 배치: 손실 확실.
- **STA-02**, **LCP-08** 감지용 Whisper / DiCoW를 앞 구간에서 미리 load: 손실 가능(동시 상주 메모리)으로 탈락.
- **LGP-08** 작은 route를 이미 올라올 모델로 넘기기: 출력이 바뀔 수 있어 탈락.
- **EVI-03**, **DIA-08** fbank를 한 번 계산해 창·chunk별로 잘라 쓰기: 손실 가능으로 탈락.
- **LDI-07** pyannote import 사슬의 LazyLoader 지연, **LDI-12** child를 ingest 직후 미리 띄우기: 기각 이력의 재도전이었으나 탈락.
- 그 밖: RUN-11, RUN-12, RUN-14, LDI-15, MED-11, MED-17, LME-13, VAD-10, VAD-12, TXM-04.

### 1.5 읽다가 찾은 정확성·결정성 문제

속도와 무관하게 "더 좋아지는" 쪽이다. 출력이 바뀌는 수정은 조건부로 분류했다.

| ID | 상태 | 요지 |
|---|---|---|
| STA-13, STB-08 | 검증 미완 | `combine_opinions` / `_geometric_pool`의 합산 순서와 dict 순서가 문자열 hash seed를 따른다(프로세스마다 다를 수 있음) |
| TXM-13 | 검증 미완 | `_sentences`의 run 언어 선택이 동률일 때 hash seed에 따라 달라진다 |
| STB-07 | 검증 미완 | `_check_labels` / `_redecode_minority`가 route를 label로 찾아, label이 같은 두 route를 구별하지 못한다 |
| STB-09 | 검증 미완 | `state.suspects`가 `id(chunk)`를 key로 써서 해제된 객체의 id 재사용 가능 |
| SML-16 | 검증 미완 | `_greedy_decoder` 생성 실패가 generate fallback으로 가지 않고 chunk 실패로 번진다 |
| DIA-17, LGP-15 | 검증 미완 | `ahead`가 load 성패와 무관하게 TF32를 꺼서, pyannote 실행 여부에 따라 언어 ID 수치의 5번째 자리가 달라진다 |
| ECA-12 | 검증 미완 | ECAPA의 tensor·모듈 생성이 프로세스 default dtype에 의존한다(다른 스레드의 모델 생성과 겹치면 값이 바뀜) |
| LCP-14 | 검증 미완 | `TextMetrics._accent_calibrated`가 run 사이에 지워지지 않는다 |
| EVI-12 | 검증 미완 | laughter feature의 `np.fft.rfft` 정밀도가 NumPy 주 버전에 따라 달라진다 |
| RUN-15 | 검증 통과 | 스테이지가 선언하지 않은 필드를 읽는다: `_check_order`와 `_BESIDE`의 join 판정이 실제 의존을 모른다 |
| LDI-16 | 검증 통과 | `analyze_on_msi.ps1`: 작은따옴표가 든 입력 파일 이름에서 원격 script가 깨진다 |
| MED-15, MED-16 | 조건부 | `wav_tags`의 홀수 길이 LIST chunk pad 미처리, 영상 끝 trim이 audio track이 아닌 컨테이너 길이 기준 |
| LOS-14 | 검증 미완 | 결과 JSON을 제자리에 한 번에 써서 중단 시 잘린 파일이 남는다 |
| DEV-03, DEV-17 | 검증 미완 | `ab_suite` 재시작 시 wall·peak가 나머지 세션만의 값으로 기록됨, `run_asr` 재개가 잘린 마지막 줄에서 깨짐 |
| FTS-01, FTS-05, FTS-20 | 검증 미완 | `accent_norms`가 record마다 `sys.path.insert`, `whisper_eval`과 `lora_export`의 merge 모델 비트 차이, `whisper_lora` resume이 중단 없는 실행을 재현하지 못함 |

## 2. 범위, 방법, 무손실 규칙

### 2.1 범위

- 대상: 2026-11-18 시점의 작업 트리(최적화 캠페인의 arm new20 코드; `text/numbers.py`의 갈리시아어 규칙 추가분은 예외일 수 있다). `src/audioanalizer` 전체(약 2.3만 줄), `bench/`, `scripts/finetune/`, `tests/`, `ops/msi/tests/opt/`(A/B 하니스).
- 이번에 한 것: 읽기와 추론(정적 분석), 기존 실측 기록의 정리, 노트북에서의 model-free 프로파일 1회(3.4절).
- 하지 않은 것: 코드 수정, git 조작, MSI 사용, 모델을 올리는 벤치마크. 따라서 이 문서의 "기대 효과"는 대부분 **추정**이고, 각 후보에 근거 유형(로그 실측 / 로그에서 유도 / 정적 추정 / 측정 필요)을 적었다.

### 2.2 방법

1. **선행 기록 레지스트리.** `ops/log/2026-11-13` ~ `2026-11-17`의 journal·results, `bench/RESULTS.md`, 코드 안의 측정 주석, `ops/msi/tests/opt/` 하니스를 10개 조각으로 나눠 읽고 하나로 병합했다(878줄). 2026-11-16/17 캠페인이 무엇을 측정했고, 채택했고, 버렸는지가 여기에 들어 있다. 4장이 그 요약이다.
2. **분석가 23명(서로 독립).** 유닛 18명은 맡은 파일의 모든 줄을 읽었고(예: `stt.py`는 제어 흐름 담당과 데이터 처리 담당 2명, `stt_models.py`는 Whisper 계열 담당과 음성 LLM·정렬기·로더 담당 2명), 횡단 렌즈 5명은 임계 경로·동시성, 모델 수명 주기와 VRAM, 스테이지 간 중복 계산, 메모리·직렬화, OS·하드웨어를 맡았다. 모두 레지스트리의 기각 목록을 먼저 읽고 "이미 한 것 너머"만 제안하도록 했다. 결과는 발견 369건이다.
3. **적대적 검증.** 검증자가 발견마다 인용된 코드를 직접 열어 (1) 사실 관계, (2) 이득 산식(측정된 예산을 넘지 못함, 임계 경로 밖의 시간은 벽시계에 안 잡힘), (3) 선행 기록과의 충돌, (4) 손실 시나리오(입력 극단, 수치 경계, 동시성, 메모리 peak, 폴백 경로)를 따졌다. 영향 S·A로 남은 후보는 별도의 2차 의견(손실 사냥·레드팀: 이득 독립 재유도, 기존 최적화와의 상호작용, 라이브러리 실현 가능성)을 받았다.
4. **검증 범위의 한계(중요).** 사용 한도 때문에 검증을 다음으로 좁혔다. 오케스트레이션·로딩 인프라·미디어/VAD·dsp 영역은 전 건 검증, 나머지 파이프라인 영역은 분석가 평가 영향 S·A·B만 검증, 영향 C와 개발 루프(`dev`)·OS/하드웨어(`ops-env`) 영역은 **미검증**이다. 미검증 항목은 표와 본문에 "검증 미완"으로 표시했고, 분석가의 주장 그대로이므로 착수 전에 사실 확인이 필요하다.
5. **조립.** 6장의 항목 본문은 분석가·검증자가 쓴 내용을 스크립트로 그대로 옮긴 것이다(요약 과정의 손실 없음). 1·3·4·7·8장은 그 결과를 읽고 따로 썼다.

### 2.3 무손실 규칙

사용자 요구는 "어느 면에서도 잃는 것이 없어야 한다. 같거나 더 좋아야 한다"이다. 후보는 아래 여덟 면 중 하나라도 나빠지면 채택할 수 없다.

| # | 면 | 기준 |
|---|---|---|
| 1 | 출력 | 전사 단어·세그먼트 경계·화자·라벨·이벤트 동일. 수치 필드는 동일하거나, 부동소수 합산 순서만 바뀌는 경우 rel 1e-6 이내이면서 어떤 결정(임계값, argmax, 정렬 순서, 반올림 경계)도 뒤집히지 않을 것 |
| 2 | 정확도 | WER / CER / cpWER / DER이 나빠지지 않을 것 (캠페인 규칙: ASR 세트별 new - base <= +0.10점이고 대응 구간 하한 <= 0, 회의는 +0.30점 이내, 합계는 나빠지지 않음) |
| 3 | 속도 | 어떤 항목도 느려지지 않을 것: 짧은 클립과 100분 파일, 첫 실행(cold)과 재실행, 새 프로세스 CLI 벽시계, GPU / CPU 전용 / model-free 모드 |
| 4 | 메모리 | peak RAM(규칙: +10 % 이내)과 peak CUDA(+5 % 이내; 6 GB 카드에서 공유 메모리로 넘치면 치명적). 증가가 아예 없는 쪽을 우선 |
| 5 | 견고성 | 모든 backend의 지연 로딩과 model-free 폴백, 실패한 스테이지의 null + 경고(`STAGE_FAILED`) 강등, 결정성(seed), 스레드 안전성(transformers의 프로세스 전역 default dtype: `_dtypelock.py`) |
| 6 | 라이선스·로컬 | permissive만(MIT / Apache-2.0 / BSD / ISC / PSF; GPL / LGPL / 비상업 금지, FFmpeg 금지), 새 네트워크 접근 없음, 비용 0 |
| 7 | 이식성 | Windows 우선, CPU 전용 모드, Python 3.11-3.13, 모든 언어 |
| 8 | 유지보수 | 변경마다 동치성 테스트(`tests/test_speed_equivalence.py` 방식), 가독성 유지 |

### 2.4 라벨 정의

**정확성 등급**

| 등급 | 뜻 | 채택 조건 |
|---|---|---|
| E0 | 구성상 동일: 같은 입력에 같은 연산을 같은 순서로. 바뀌는 것은 스케줄링, 동일 값의 재사용, I/O, 컨테이너뿐 | 리뷰 + 회귀 테스트 |
| E1 | 비트 동일이 예상되나 증명이 필요: 원소별 연산·순서를 지키는 벡터화, 같은 커널·같은 shape의 배치, 값이 의존하는 모든 것을 key로 한 캐시 | 옛 구현 대비 동치성 테스트(무작위 + 경계 입력) |
| E2 | 부동소수 반올림 수준 차이만: 합산 순서 변경, float32 경로 | 어떤 하류 결정이 뒤집힐 수 있는지 밝히고 배제 + A/B의 rel 1e-6 검사 |
| E3 | 모델·결정 수준의 출력이 바뀔 수 있음: 배치 구성·패딩·dtype·커널·알고리즘·임계값 변경 | A/B 합격 규칙으로 동등 이상이 증명될 때만. 이 문서에서는 "조건부"로 따로 분류 |

**영향**(검증자가 재평가한 값): S = quick 회의(75 s)에서 3 s 이상, 또는 어떤 항목 벽시계의 5 % 이상, 또는 peak 300 MB 이상, 또는 긴 파일을 지배하는 초선형 항 제거. A = 0.5-3 s, 1-5 %, 50-300 MB. B = 0.05-0.5 s 또는 긴 파일에서 분명한 분당 절감. C = 미세 최적화·코드 건강.

**공수**: XS 분 단위, S 약 1시간, M 반나절, L 수일, XL 재설계.

**우선순위**(기계적으로 부여): P0 = 영향 S·A이면서 E0·E1이고 공수 M 이하. P1 = 그 밖의 영향 S·A, 또는 영향 B이면서 E0·E1이고 공수 S 이하. P2 = 그 밖의 영향 B, 또는 영향 C이면서 E0·E1이고 공수 S 이하. P3 = 나머지. X = 조건부(E3).

**상태**: 채택 후보(검증 통과) / 채택 후보(검증 미완) / 조건부(E3) / 기각(사실 오류, 이미 채택됨, 기존 기각 사유 유효, 손실 불가피, 2차 의견에서 탈락) / 중복(같은 변경을 다른 분석가도 제안: 더 완전한 쪽으로 병합).

## 3. 현재 시간·메모리 예산

수치는 `ops/log/2026-11-17/results.md`의 실측이다(MSI: RTX 3060 Laptop 6 GB, 논리 CPU 12개, Python 3.12, transformers 5.22.2). 최적화의 상한은 여기서 정해진다: 어떤 절감도 그것이 속한 구간의 측정 시간을 넘을 수 없다.

### 3.1 quick suite (arm new20)

| 항목 | 벽시계 s | peak RAM MB | peak CUDA MB |
|---|---|---|---|
| fleurs_en_us (30 발화) | 41 | 2623 | 4804 |
| fleurs_ja_jp (30) | 59 | 2686 | 4166 |
| fleurs_ko_kr (30) | 45 | 2263 | 4330 |
| ls_other (LibriSpeech other 50) | 51 | 4003 | 4797 |
| meet_EN2002b-5m (5분 영어 회의) | 75 | 5289 | 4836 |
| mix_de | 35 | 5170 | 4614 |
| **합계** | **307** (base 902, 2.94배) | | |

- 발화 세트 4개는 `run_asr`로 돌아 러너의 기능(prefetch, 자식 프로세스, gc freeze)을 쓰지 않는다. arm new10 이후 이 4개는 1초 넘게 움직인 적이 없고, 이후의 이득은 모두 분석 항목 2개(회의, mix_de)에서 나왔다.
- 실행 간 잡음: 회의의 벽시계는 실행마다 약 2 s 움직인다. 같은 코드의 base 재실행은 902 s 대 880 s였다.
- peak CUDA 4.84 GB는 6 GB 카드의 약 80 %다. 여유는 항목에 따라 90-171 MB로 측정된 구간도 있다(Granite 배치 행 수를 3으로 묶은 이유).

### 3.2 5분 회의(EN2002b-5m)의 분해

타이머를 건 실행(analyze 82.9 s, STT는 arm new12/new13b와 같음) 기준이다.

| 구간 | 초 | 내용 |
|---|---|---|
| 전방(프로세스 시작 → STT 시작) | 14.26 | pyannote import 사슬이 자기 스레드에서 7.8 s, main은 약 4 s 대기. Diarization 7.59 s 중 pyannote 실행은 3.76-3.81 s뿐이고 나머지는 import·load 대기 |
| `Stt.__call__` | 53.15 | 아래 4줄의 합 |
| - `_detect_unknown` | 10.71 | Whisper load 1.99 + `detect_language` 35회 x 251 ms |
| - `_run_routes` | 38.75 | Granite 17.67 (load 1.66, 배치 행 11.95, 단건 0.51, sparse 재디코드 3.55 → new15부터 2.31) / Qwen3-ASR 2.91 (load 1.87, 3회 1.04) / Whisper 17.43 (load 1.22, 5 chunk 14.69: transcribe 13회 중 **대안 언어 decode 1회가 9.14 s**, sparse 재디코드 1.52) |
| - `_align_untimed` | 3.68 | 정렬기 load 1.38 + 정렬 21회 2.08 (호출당 약 100 ms 고정) |
| - release (gc, empty_cache) | 0.92 | 6회 |
| `SpeakerStt` (DiCoW) | 8.31 | load 1.10 + 4 batch 7.02 (encoder가 5.1-5.2 s) |
| `AudioEventsStage` | 5.06 | AST load 2.05 (sentiment preload와 겹침; 단독이면 0.2) |
| 꼬리 | - | prosody 1.69 (자식 프로세스), interaction 0.02, text_metrics 3.75 (Laya load 2.6, 그중 tokenizer parse가 GIL을 약 1.0 s 보유) |

- **STT 두 스테이지가 실행의 약 80 %**(stt 51-52 s + speaker_stt 8.3 s / 75-80 s)다. 여기서 1 %는 약 0.6 s다.
- import 자체 시간 6.45 s(torch 2.1, scipy 0.9, transformers 0.4). 순환 GC는 STT 시작 뒤 1.4 s였고 `gc.freeze` 뒤 0.29 s다.
- GPU 점유율: Whisper beam search 76 %, 언어 감지 82 %, Granite 92 %. Whisper beam step은 약 17 ms인데 가중치 읽기 하한은 약 6 ms다(남은 최대 덩어리 중 하나).
- 모델 load는 회의 한 번에 7회 안팎이다(감지용 Whisper, Granite, Qwen3-ASR, catch-all Whisper, 정렬기, DiCoW, AST, Laya). `_fastload` 이후 각 0.7-2.0 s다.

### 3.3 arm별 이력(요약)

| arm | 합계 s | 추가한 것 | 판정 |
|---|---|---|---|
| base | 902 | - | 기준 |
| new(-b) | 470 | pyannote 임베딩 배치, 감지·tier Whisper 공유, VAD inference_mode, f0 / Welch / prosody / `subtract_spans` / speaker_stt CPU 작업, encoder memo, Granite·Qwen3-ASR·Whisper graph decoder, DiCoW 배치 | 채택 (`stt.whisper_sdpa`는 끔) |
| new2 | 406 | suppress mask, device load, `decode_rows`, ALIGN 64, 음성 LLM 기본 배치, `_pkgmap` | 기각 (FLEURS 한국어 오류 1건: Qwen3-ASR 배치) |
| new3 | 412 | new2 + Qwen3-ASR 단건 + `_tfimport` | 채택 |
| new4 / new5 | 360 / 359 | `_fastload` / AST도 같은 로더로 | 채택 |
| new6 / new7 | 350 / 349 | `Diarization.prefetch`, 1회 호출 VAD, AST feature 겹침 / 단어 타이밍(GPU median filter, 반대각선 DTW) | 채택 |
| new9 | 329 | 감지 encoding 보관, `_AHEAD`, `_silero_batch`, prosody를 꼬리 옆 스레드로, Laya preload | 채택 |
| new10 / new11 / new12 | 318 / 316 / 315 | `_fastload` 파일 유지 + VAD front 워커 스레드 / log-mel 선계산 / prosody 자식 프로세스 | 채택 |
| new13(b) / new14 / new16 / new17 / new19(x) | - | 다음 clip encoder 선행 / AST 조기 load / 정렬기 배치 / AST를 DiCoW 옆 스레드로 / warm import | 기각 (메모리 누수 또는 이득 없음 또는 출력 변화) |
| new15 / new18c | 313 / 312 | Granite sparse 재디코드 조각 배치 / `_dtypelock` + `_tmimport` + `Stt.prefetch` | 채택 |
| **new20** | **307** | `runner._freeze_gc` | 채택 (현재 저장소) |

항목별 추이(fleurs_en / ja / ko / ls_other / 회의 / mix_de): base 109 / 179 / 116 / 132 / 280 / 86 → new20 41 / 59 / 45 / 51 / 75 / 35.

### 3.4 노트북 실측 프로파일(model-free, 참고용)

이번 분석에서 유일하게 새로 잰 수치다. 조건: 개발 노트북(Ryzen 9 5900HS), Python 3.14.7, `Config.model_free()`(energy VAD, MFCC + Ward 화자 분리, 모델 없음), `tests/synth.py` 합성 3화자 대화, 가짜 전사(턴 안에 0.37 s마다 영어 단어)를 stt 자리에 주입, cProfile, 단일 스레드, 길이별 1회. **MSI도 아니고 실제 음성도 아니므로 절대값이 아니라 추세와 함수별 비중만 본다.**

| 스테이지 | 2분 | 20분 | 60분 | 20→60 비율 (3.0 = 선형) |
|---|---|---|---|---|
| vad (energy) | 0.020 | 0.200 | 0.575 | 2.9 |
| audio_quality | 0.241 | 2.660 | 7.487 | 2.8 |
| diarization (simple) | 0.336 | 3.754 | 10.970 | 2.9 |
| **align** | 0.006 | 0.513 | 4.461 | **8.7 (2차)** |
| prosody | 1.321 | 15.923 | 47.901 | 3.0 |
| **interaction** | 0.011 | 0.205 | 1.038 | **5.1 (초선형)** |
| text_metrics (sentiment·accent 없음) | 0.053 | 0.462 | 1.468 | 3.2 |
| 전체 | 2.03 | 23.78 | 74.02 | 3.1 |

- `align.py`의 `_overlap`이 20분에 64.7만 회, 60분에 588만 회 호출된다(오디오 3배에 9.1배). `_overlap_by_speaker`가 호출마다 화자 분리 세그먼트 전체를 훑기 때문이다(O(단어 x 세그먼트)). 지금까지의 A/B는 5분 회의가 최장이라 드러나지 않았다.
- `interaction.py`의 `_transcript_counts`도 `_overlap`을 60분에 77.4만 회 부른다.
- prosody 47.9 s(60분)의 내역: `voice_quality._walk`(순수 Python pulse walk) 자체 6.3 s, `_collect_periods` 누적 17.6 s, `_formants` 14.4 s(`_burg_lpc` 자체 3.8 s, `numpy.linalg.eigvals` 2.8 s), `_periodicity` 10.0 s, 짧은 벡터의 `np.correlate` 44만 회, 내장 `max` / `min` / `round` 수백만 회.
- simple 화자 분리 11.0 s 중 `_window_features`가 10.5 s다(`estimate_f0_hz` 6.8 s와 `mfcc` 3.3 s가 창마다 12,264회, `_dct_matrix`가 창마다 다시 만들어져 0.33 s).
- audio_quality 7.5 s: `measure_levels` 3.8 s(`_true_peak` 2.6 s, `resample_poly` 2,016회), `hum_frequency_hz` 1.66 s.

## 4. 이미 한 것과 버린 것 (2026-11-16/17 캠페인)

출처는 `journey.md`의 2026-11-16, 2026-11-17 부분과 `ops/log/2026-11-16/`, `ops/log/2026-11-17/`의 `results.md`다. 아래 태그(`opt-...`)로 원문을 찾을 수 있다. **4.3의 목록은 "새 각도 없이는 다시 제안하지 말 것" 목록**이고, 이번 분석의 후보는 이 목록을 통과한 것만 남겼다(부록 B에 분석가들이 이 목록 때문에 스스로 뺀 아이디어가 있다).

### 4.1 측정 방법과 합격 규칙

- 하니스(`ops/msi/tests/opt/`): `ab_run.py`가 한 항목을 한 arm의 코드로 실행한다(arm은 `D:\aa-opt\<arm>`의 전체 복사본; import된 패키지가 그 arm 것이 아니면 실행 거부; random / numpy / torch seed 0; 벽시계, peak RAM(working set), peak CUDA 기록). `ab_suite.ps1`이 quick(약 25분: EN2002b-5m, mix_de, FLEURS en / ja / ko 각 30, LibriSpeech other 50) 또는 full(약 4시간: AMI 회의 6개, mix 4개, 영어 리더보드 7세트, FLEURS 12개 언어, VoxPopuli 4개 언어)을 돌리고, `ab_compare.py`가 base arm의 채점기로 양쪽을 채점해 규칙을 검사하고 바뀐 출력 필드 그룹을 나열한다.
- 합격 규칙(최적화 실행 전에 고정): 2.3절 표의 2번·4번 기준 + "바뀐 전사·화자 분리의 하류가 아닌 출력은 rel 1e-6까지 동일".
- 확인된 함정: (1) Python 3.12 cProfile은 torch decorator와 로더 스레드가 만나는 곳에서 트리가 깨지고 GPU 대기를 보지 못한다(text_metrics 61.5 s, "run 안의 load가 2-3배 느리다"는 둘 다 프로파일러의 산물이었다). (2) `ab_run.py`는 타이머 전에 torch를 import하므로 import 관련 변경은 새 프로세스 CLI(`cli_wall.ps1`)로만 잴 수 있다. (3) 연속 실행의 첫 회의 실행은 화자 분리가 약 3 s 느리다. (4) MSI에서 GPU 작업 2개를 동시에 돌리면 Windows가 GPU 메모리를 페이징해 둘 다 거의 멈춘다. (5) full suite A/B의 결과는 아직 없다: 지금까지의 모든 판정이 quick 6항목에 기대고, 5분보다 긴 회의에서 최적화 arm을 잰 결과가 없다. `journey.md`의 2026-11-18 부분에 따르면 기준선 `opt-base-full`(33항목)은 2026-11-17 23:51에 7시간 12분 만에 끝났고, new20 쪽 `opt-new20-full`과 비교 작업 `opt-cmp-full-n20`은 2026-11-18 02:19에 큐에 들어갔다(그 전에 돌던 `opt-new-full`은 new20이 아닌 첫 arm의 코드였어서 중단됐다).

### 4.2 채택되어 지금 코드에 있는 것

- **import·시작**: `_pkgmap`(packages_distributions의 stat 2.7-3.5 s 제거, transformers import 8.1-8.4 → 4.6-4.9 s), `_tfimport`(models 폴더 lazy-import 구조를 파일 stat key로 캐시), `_tmimport`(torchmetrics가 transformers를 끌어오지 않게 해 임계 경로에서 이동), `Stt.prefetch`(Whisper 클래스 import를 pyannote의 GPU 실행 옆으로), `FRONT_LOADS` 락(전방 import 직렬화).
- **모델 로딩**: `_fastload`(safetensors를 4스레드 readinto + pinned buffer 2개로 GPU에 직접; 5개 모델 load 합 46.2 → 17.0 s, 비트 동일), accelerate의 device_map load(peak RAM 2.8-5.5 → 1.2-2.5 GB), AST도 같은 로더, `_dtypelock`(동시 구성 시 default dtype 경합 방지).
- **오케스트레이션**: `Diarization.prefetch`(pyannote load를 ingest 직후 백그라운드로, 2.6-3.6 s), `_AHEAD`(언어 ID를 pyannote load 대기 안에서 TF32를 끄고 실행), `_BESIDE`(prosody를 꼬리 옆에서), `_LOAD_AT`(Laya preload), `_IN_CHILD`(prosody를 STT 시작 때 자식 프로세스에서; 화자 분리된 오디오 60 s 이상일 때), `_freeze_gc`.
- **VAD**: inference_mode, `audio_forward` 1회 호출(워밍업 2회 후), `_silero_batch`(stateless front를 워커 스레드 4개로: 3.70 → 1.31 s, 257,832 창 비트 동일), 긴 침묵에 대한 2차 pass(정확도 이유로 유지).
- **화자 분리**: `_embeddings_per_chunk`(chunk당 ResNet 1회 + 화자별 pooling, 마지막 batch를 채워 cuDNN의 새 shape 지연 제거: 3-14배).
- **STT**: 감지용 Whisper를 Whisper tier에 재사용(`_idle`), 감지 encoding 보관(`_keep_encoding`), suppress mask 캐시, Granite·Qwen3-ASR의 캡처된 graph greedy step(약 3배), Granite 배치 행(`decode_rows`, ALIGN 64, `ROW_BUDGET`으로 3행), sparse 재디코드 조각 배치(Granite), Whisper 단어 타이밍 1.8배(GPU median filter, 반대각선 DTW), log-mel feature 선계산(감지, DiCoW), beam reorder를 self-attention에만, cross-attention을 입력당 1회.
- **DiCoW**: 창 batch, sdpa, graph, 1차 단어 색인 1회 구축, 창 근처 세그먼트만으로 activity 구성.
- **CPU 스테이지**: `subtract_spans` 한 번의 sweep(예전의 2차 스캔 제거), f0 track / Welch 블록화와 `run_blocks` 스레드, prosody timeline의 slice·searchsorted, AST feature를 GPU 실행과 겹침.

### 4.3 측정 후 기각·보류된 것

**프로세스 시작·import**
- VAD 동안 transformers / pyannote를 자유 스레드에서 import: 순환 import가 반쯤 초기화된 모듈을 넘겨줄 수 있음.
- 전방에서 백그라운드 import 2개 동시: GIL을 나눠 쓰고 서로의 모듈 락을 잡음(`FRONT_LOADS`로 직렬화).
- pyannote import에서 lightning / torch._dynamo / networkx / sympy를 대역 모듈로 잘라내기: pyannote 모델 클래스가 lightning을 필요로 함, 정확한 변경이 아님(opt-imp-n10). pandas / matplotlib / optuna 대역: 수십분의 1초, 미시도.
- CLI 시작 시 warm import(`_warmimports`, new19): 새 프로세스에서 회의 80.64 → 81.43 s. A/B의 이득은 타이머 전에 torch가 import된 탓(opt-cliwall-n19). new19x의 네 설정도 두 항목 모두에서 빠른 것이 없음: GIL에 묶인 import는 겹쳐 봐야 끼워 넣기일 뿐(opt-clivar-n19x).
- `re._MAXCACHE` 확대, `LogitsProcessorList`의 `inspect.signature` 캐시: 잡음 수준 또는 회의당 0.06 s.

**모델 로딩**
- DiCoW의 fp32 → fp16 변환을 GPU에서 통째로: peak CUDA 1543 → 3094 MB(opt-load-cast).
- transformers 로딩 스레드 2 / 8, readinto 스레드 8: 차이 없음(opt-load-phases, opt-fl3).
- 메모리 맵 / `cudaHostRegister` 로딩: 1.2-3.0 s 대 readinto 0.69 s, working set +3.0 GB(opt-fl4b).
- transformers에 준비된 state_dict 전달, `load_file`로 GPU 직행: 거부되거나 느리고 peak가 높음.
- `_fastload` chunk 4 / 64 MB: 잡음(opt-fl2).

**오케스트레이션**
- STT를 화자 분리 앞으로: STT가 `ctx.diar_segments`를 읽음(같은 화자의 언어), 정확하지 않음.
- 언어 ID를 그냥 화자 분리 앞으로: TF32 상태 때문에 confidence가 5번째 자리에서 달라짐. TF32를 끈 채로만 채택.
- 스레드 switch interval 1 ms: 0.5-2.3 s 느림. 꼬리의 추가 겹침: 꼬리는 GIL에 묶여 겹침당 0.3-0.6 s뿐(opt-tail2).
- 짧은 오디오(60 s 미만)의 자식 프로세스: 시작 비용이 계산 비용과 같음.
- pyannote 대기 구간에 다른 torch 작업 끼우기: import가 약 12.5 s까지 GIL을 쥠.
- MSI의 전원 계획·냉각 변경: 사용자의 설정이라 손대지 않음(내용상 기각은 아님).

**VAD**
- Silero를 torch 스레드 2 / 4로: 꾸준한 이득 없음, 4스레드는 확률 1,926개와 1,199개가 달라짐(opt-vad-threads).
- 워밍업 없는 `audio_forward`: TorchScript 첫 호출 프로파일링으로 4.5 s 대 3.0 s. Python 루프 VAD와 백그라운드 pyannote load 병행: VAD 3.4 → 5.4 s.
- Silero를 oneDNN convolution이나 벡터화 sigmoid로 배치: 마지막 비트가 달라짐. front 워커 6개: 4개보다 낫지 않음.
- 2차 pass 제거: 정확도 손실(FLEURS ja CER 9.70 대 14.39). ONNX 모델: onnxruntime 미설치로 미시도(반증된 것은 아님).

**화자 분리**
- cuDNN autotuner: 9.6 s 대 3.8 s. channels_last: 4.6 s. 둘 다 2e-6 이내로만 일치(opt-diar-parts).
- 임베딩 ResNet의 TF32 / fp16: pyannote가 정확도 때문에 끄는 것, 미시도. 겹치는 chunk 사이 작업 공유: chunk마다 자기 평균으로 centering됨.

**언어 ID**
- ECAPA 창의 패딩 배치 또는 길이별 CUDA graph: reflect padding이 배치의 0을 봄, 거의 모든 창의 길이가 다름.
- 모든 창을 큐에 넣고 나중에 읽기: 약 20 ms, launch에 묶임(opt-lid-prof).

**Whisper**
- 감지의 길이별 CUDA graph, 보관한 token id, graph로 만든 decoder step: 정확하지만 빨라지지 않음(clip당 267 ms는 GPU 시간)(opt-detect).
- 라우터 Whisper의 sdpa: graph와 함께 3 %, 텍스트 1건과 단어 시간이 바뀜(opt-gfix2).
- encoder 또는 감지 decoder step의 배치: 비트 동일한 행 0개(opt-wbatch).
- beam search에 clip 2개 쌓기: 토큰 동일, 그 구간 1.10-1.46배지만 +1.2 GB, 3-4개는 넘침(opt-wbatch). ← 메모리만 풀면 되는 미완의 실마리(4.4의 3번).
- 다음 step을 대기 전에 큐잉하는 beam search(`_beam_overlap`): 정확, 1 % 이내, 루프가 GPU에 묶임(opt-beam). 한 버퍼 위의 fused beam reorder: 60 토큰 넘으면 25-35 % 손해(opt-reorder2).
- 이 clip의 DTW 옆에서 다음 clip의 encoder(`encode_next`): CPU 부분이 clip당 9-10 ms뿐, 315 → 316 s, 첫 버전은 3.36 GB 누수(new13, new13b).
- `generate(return_token_timestamps=True)` / `output_attentions=True`: 첫 단어가 틀리거나 모든 beam의 cross-attention을 보관(약 1 GB).
- faster-whisper / CTranslate2, `qwen-asr`, speechbrain, librosa, praat-parselmouth, FFmpeg: 라이선스 또는 버전 고정 문제.

**음성 LLM (Granite, Qwen3-ASR)**
- generate의 static cache(13 % 느림), "cudagraphs" compile(46 % 느림), triton compile(Windows에 triton 없음)(opt-cg-bench).
- 패딩 배치 generate(첫 형태의 `llm_batch`): 텍스트 18개 중 13-15개만 일치, B=4에서 +414 MB. batch 8: B=4 대비 6 %에 774 MB 추가.
- Granite 한 step에 4행: 여유를 넘는 +431 / +390 MB, `ROW_BUDGET`으로 3행.
- Qwen3-ASR 배치 행: 14개 중 12개 일치, FLEURS 한국어에서 실제 오류 1건(new2). 프로세서 안에서 배치 패딩: clip 끝의 STFT 가장자리가 바뀜.
- 캡처된 step마다 CUDA graph pool, 교체된 step 참조: `empty_cache` 뒤 illegal memory access(opt-gfree-toy).

**라우팅·정렬기·DiCoW**
- catch-all Whisper route를 감지용 Whisper로 먼저(load 1회 절약, 약 1.4 s): sparse 검사가 비교하는 대상이 바뀜.
- 대안 언어 decode(9.14 s)의 temperature fallback 시도 건너뛰기: 실패한 시도도 채택될 수 있음. rescoring에 상한 두기: 출력이 바뀜.
- 속도를 위해 이탈리아어를 Qwen3-ASR로, 독일어를 Granite로: 정확도 이득이 분명해 Whisper로 옮긴 것.
- 10 s보다 짧게 잘라 재디코드: 더 나빠짐.
- 정렬기 프로세서 자체 배치: 352단어 중 3개가 이동. CUDA에서 손으로 패딩한 배치(new16): bf16에서 mix_de 출력 변화, 속도 이득 없음, RAM +25-28 %.
- DiCoW의 encoder 출력 기억: 화자 mask에 의존함.

**CPU 스테이지와 꼬리**
- interaction의 all-pairs `overlaps_with` 재작성: 100분 회의에서 1 s 미만이라 보류. (3.4절의 프로파일은 다른 함수 `_transcript_counts`의 초선형 증가를 보여 준다.)
- 음성 품질 블록을 스레드로: period walk가 Python. CPU 스레드 4개 초과: 메모리 대역폭.
- AST를 main thread에서 일찍 load(new14): 편차 안. AST를 DiCoW 옆 스레드에서(new17): 시간이 옮겨 갔을 뿐(speaker_stt 8 → 11, text_metrics 1 → 3).
- 밖에서 `laya.load` 줄이기: tokenizer의 `from_file`이 GIL을 쥠, 정확한 절단 없음.

### 4.4 로그가 남긴 미완의 실마리

로그 스스로 "다음"으로 적었거나 빈 채로 둔 것이다. 이번 후보의 상당수가 여기서 출발한다.

1. full suite A/B의 결과가 없다. 5분보다 긴 회의에서 최적화 arm을 잰 결과가 없다(2026-11-18 기준: base 쪽은 완료, new20 쪽은 큐에 있음. 4.1절).
2. Whisper beam step 16.3-17 ms 대 가중치 읽기 하한 5-6 ms. transcribe의 GPU 유휴 24 %는 scoring·단어 타이밍 pass와 feature에 있음. `_score` 1.73-2.20 s.
3. 2개 쌓은 beam search는 토큰 동일이고 1.1-1.5배인데, static cache와 cross-attention K/V의 +1.2 GB에만 막혀 있고 그 메모리는 공략하지 않았다.
4. Whisper 감지: 회의 35 x 251 ms, ls_other 14.27 s. encoder에 묶임, 모든 clip을 30 s로 패딩.
5. 대안 언어 decode 한 번에 9.14 s. 정확한 지름길을 찾지 못함.
6. 첫 route가 다른 모델인 파일에서 Whisper가 두 번 load됨(각 1.06-1.36 s). release 6회 0.92 s.
7. Granite: batch 1에서 토큰당 약 10 ms가 가중치 읽기 하한. 남은 지렛대는 행 배치인데 메모리에 막힘. 행별 prefill이 직렬.
8. Qwen3-ASR: "남은 유일한 긴 직렬 구간"(fleurs_ko에서 16 x 2.0 s). 단건 텍스트를 재현하는 배치 형태가 없음.
9. 정렬기: id 19개에서 657개까지 호출당 79-108 ms 고정. 왜 그런지 프로파일한 적 없음.
10. DiCoW: 7.0 s 중 encoder 5.1-5.2 s. 창마다 teacher-forced pass 2회. 원본 코드의 RTFx 20-25와 포팅을 비교한 적 없음.
11. 언어 ID: 14 ms 창 하나에 kernel launch 316회와 host sync 4회. 같은 길이끼리의 무패딩 배치는 논의된 적 없음.
12. 화자 분리: 3.8 s 중 ResNet 3.1 s(chunk 16개 batch당 173 ms, fp32), CPU 쪽 fbank 0.36-0.39 s. pyannote load의 구성(persistent_load 1.17 s, `inspect.stack` 2회 0.58 s, realpath 0.38 s)은 이름만 붙이고 자르지 않음.
13. 전방은 "GIL에 묶인 한 구간": pyannote 사슬(torch 1.20, sympy 0.65, pandas 0.46, matplotlib 0.39, networkx 0.34, sklearn 0.33, lightning 0.30, torchmetrics 0.30 s), VAD, 언어 ID가 나눠 씀. 언어 ID는 거기서 2.1 → 4.2-4.5 s.
14. 정확한 절단을 검토한 적 없는 import 비용: torch 2.1-2.2 s, 실행 자체 모듈 1.7-1.98 s, scipy 0.90 s, transformers 3.27 s + Whisper modeling 0.56 s(`stt-imports` 스레드), 프로세스 시작·종료 1.3 s.
15. load마다의 transformers 오버헤드: Whisper의 `WeightTransform` 준비 0.90 s(정규식 compile 0.58 s), processor 0.24 s, meta-device 구성 0.20 s.
16. AST load: 실행 안에서 1.90-2.05 s 대 단독 0.2 s(Laya preload의 GIL 보유 옆). audio_events 4.6-4.9 s 대 자기 일 2.2-2.8 s.
17. Laya: tokenizer 1.62 s(GIL), `load_state_dict` 0.42 s를 CPU에서 한 뒤 `.to(cuda)` 0.35 s, 첫 predict 0.32 s 대 0.03 s.
18. GC: freeze 뒤에도 gen2 0.72-0.88 s, gen0 + gen1 약 0.4 s. STT 전에 얼어 있는 객체 377개는 추적하지 않음.
19. `run_asr`(발화 세트, 벤치)에는 러너의 기능이 없다: gc freeze, 자식 프로세스, prefetch 순서.
20. Silero: LSTM 부분이 직렬(단일 스레드 3.70 s 중 1.18 s). import가 남기는 프로세스 전역 `set_num_threads(1)`. VAD 뒤 놀고 있는 워커 스레드 4개. ONNX 모델 미시험.
21. prosody의 음성 품질 pulse walk는 Python. 긴 회의에서 단일 스레드 CPU 스테이지가 보였으나 프로파일하지 않음.
22. `subtract_spans` 수정 뒤 긴 회의의 text_metrics를 다시 재지 않음(수정 전 59-70 s).
23. prosody 외의 CPU 스테이지(audio_quality, interaction, text_metrics)를 GPU 스테이지 옆으로: 2026-11-16에 보류.
24. 오디오 분당 STT 시간이 녹음에 따라 13.5-42.7 s로 퍼짐. chunk별로 재지 않음.
25. `_pkgmap`의 새 환경 첫 실행은 계산·저장(+1 s가량).
26. MSI 전원 계획(Balanced)과 열 스로틀링(2100 MHz 중 1477-1732 MHz): 사용자 설정, 보고만 함.
27. new20 quick A/B에서 회의가 80 → 75 s인데 새 프로세스 CLI에서는 0.5 s뿐인 차이는 설명되지 않음.

## 5. 횡단 분석

파일 하나에 묶이지 않는 네 가지 관점의 분석이다. 각 렌즈가 낸 후보의 상세는 6장의 해당 영역에 있고, OS·하드웨어 렌즈(LOS)의 분석은 6장의 마지막 절에 있다. 이 장의 본문은 분석가가 쓴 그대로이며, 수치의 근거 유형과 검증 여부는 각 후보의 항목에서 확인한다.

### 5.1 임계 경로 · 동시성 · 구조적 선택지

**LCP: 실행의 임계 경로와 동시성 구조**

**runner.run (runner.py:247-334).** stage 목록을 차례로 돌리는 스케줄러다. 자체 비용은 O(stage 수²)의 리스트 연산뿐이라 무시할 수 있고, super-linear 항은 없다. 네 가지 재배치 장치가 있다: `_AHEAD`(language_id 를 pyannote load 대기 안으로), `_BESIDE`(prosody 를 thread 로), `_LOAD_AT`(laya preload), `_IN_CHILD`(prosody 를 child process 로). STT 시작 시 `gc.freeze` 를 건다.

**quick meeting 의 시간선 (new18c/new20 로그).**
- 0-1.7 s stage 모듈 import, 1.7-3.9 s `_resolve_device` 의 `import torch`, 3.9-4.1 s ingest.
- 4.1 s 에 prefetch 시작: `audioanalizer-pyannote-load` thread 가 4.10-10.29 s 동안 `FRONT_LOADS` 를 쥔다. main 은 VAD 0.9 s, audio_quality 0.42 s, language ID 4.38 s(단독 2.1 s)를 돌고 0.38 s 기다린다.
- 10.29-14.25 s pyannote run. 그 옆에서 `stt-imports` thread 가 transformers 3.27 s + Whisper 0.56 s 를 import 한다.
- 14.26 s STT 시작(child spawn, gc freeze). STT 51-53 s, speaker_stt 8.3 s.
- tail: align, interaction 0.02 s, audio_events 4.9 s(자체 2.8 s), text_metrics 1.15 s, assemble, JSON.

**병목의 성격.**
- front 는 GIL 포화 구간이다. pyannote import 체인, VAD, language ID 의 단독 시간 합이 실제 구간 길이와 거의 같아서, thread 로 겹쳐도 이득이 없다(R9, R10).
- STT 와 DiCoW 는 GPU 바운드다. 이 60 s 동안 CPU 11개가 비지만, STT 결과 없이 미리 할 수 있는 CPU 일은 prosody(이미 child)와 audio_quality 뿐이다.
- tail 은 laya load 가 GIL 을 약 2.1 s 쥐어 AST 구간을 늘린다(R37: audio_events 2.78 → 4.22-4.89 s). preload 의 순이득은 약 0.5 s 에 그친다.
- child 안의 prosody 는 GPU 모드에서 임계 경로 밖이다(1.87 s, 필요 시점은 60 s 뒤). 따라서 prosody 최적화는 CPU-only / model-free 모드에서만 wall 이득이 된다.

**base.py Context.** `overlap_spans` 는 호출마다 O(D log D) (화자별 union + event 정렬)이고, `speaker_spans(exclude_overlap=True)` 가 매번 다시 부른다. `speaker_ids` 는 O(D) 정렬 집합, `speaker_segments` 는 O(N), `speaker_words` 는 O(W) 전체 스캔이다. 각각 화자 수 S 만큼 stage 마다 반복되어 O(S·D log D), O(S·W) 가 된다. `subtract_spans` 는 선형으로 고쳐져 있다.

**_child_stage.** header pickle 뒤에 오디오 4T·16000 바이트를 pipe 로 보내고(O(T)), child 가 사본을 만든다. child 는 패키지 `__init__` 때문에 stage 14개를 모두 import 한다(1.75 s, 108 MB).

**긴 파일.** main 경로의 VAD + audio_quality + language ID 가 T 에 비례하므로 load thread(고정 약 6 s)보다 길어진다. 이 구간에서 GPU 가 논다. tail 의 align O(W·D), interaction O(N²) (laptop profile 60분: 4.46 s, 1.04 s)는 다른 unit 소관이지만 main thread 직렬 구간에 놓여 있다.

**구조 선택지 평가.**
- (a) 여러 파일을 한 프로세스에서: 둘째 파일부터 약 11 s/파일로 가장 큰 남은 구조적 지렛대다. 조건은 CUDA 상주 모델(AST, laya, accent)을 STT peak 전에 비우는 것이다.
- (b) GPU process + CPU worker: 이미 prosody child 로 실현됐다. 추가 후보는 audio_quality 하나다.
- (c) 두 모델 동시 상주: Whisper 2944 MB + Granite 4412 MB / Qwen 3888 MB 는 6 GB 를 넘는다. aligner 1750 + DiCoW 1543 MB 만 들어간다.
- (d) free-threaded Python: 의존 패키지 지원이 불확실하고 R19 의 default dtype 경합이 커지며, 대상 장비는 3.12 다. 지금은 채택할 수 없다.

**이 렌즈가 낸 후보** (상세는 6장의 해당 영역)

| ID | 영역 | 제목 | 상태 | 영향 | 정확성 | 우선순위 |
|---|---|---|---|---|---|---|
| LCP-02 | prosody-voice | `Prosody.child_worth` 가 STT 에 일이 있는지 보지 않는다: stt.backend none (model-free) 실행은 child 시작 비… | 채택 후보 | A | E0 | P0 |
| LCP-01 | orchestration | 여러 파일을 한 프로세스에서 처리하는 배치 모드: 둘째 파일부터 import, 상주 모델 load, 프로세스 시작/종료를 다시 내지 않는다 | 채택 후보 | S | E1 | P1 |
| LCP-04 | orchestration | laya preload 를 prosody 자리 대신 speaker_stt 시작으로 옮겨 DiCoW encoder 의 GPU 대기 안에 넣는다 | 채택 후보 | B | E0 | P1 |
| LCP-06 | dsp-quality | audio_quality 를 `_Beside` thread 로 돌려 diarization 과 language ID 옆에 둔다 (prosody child 시작 전… | 채택 후보 | B | E0 | P1 |
| LCP-07 | orchestration | ingest 를 `import torch` 와 prefetch 뒤에 직렬로 두지 않는다: probe 가 통과하면 decode 와 겹친다 | 채택 후보 | B | E0 | P1 |
| LCP-14 | text | `TextMetrics._accent_calibrated` 가 run 사이에 지워지지 않아 이전 파일의 화자 플래그가 남는다 | 채택 후보(검증 미완) | C | E0 | P2 |
| LCP-08 | stt-routing | DiCoW load 를 aligner 의 alignment 구간 옆에서 미리 시작한다 (aligner 1750 + DiCoW 1543 MB 동시 상주) | 기각 | C | E1 | - |
| LCP-03 | events-interaction | 한 프로세스에서 `run` 을 두 번 부르면 AST, laya, accent ECAPA 가 CUDA 에 남은 채 다음 파일의 STT peak 를 맞는다 | 중복 | A | E0 | - |
| LCP-10 | media-vad | 원본 파일의 sha256 을 decode 뒤에 직렬로 하지 않고 decode 옆 thread 에서 계산한다 | 중복 | B | E0 | - |
| LCP-05 | orchestration | JSON 을 쓴 뒤 interpreter 종료 절차를 건너뛰는 빠른 종료 (CLI 진입점 한정) | 중복 | B | E0 | - |
| LCP-12 | orchestration | `gc.unfreeze()` 가 assemble 과 JSON 직렬화보다 먼저 실행된다 | 중복 | C | E0 | - |
| LCP-11 | orchestration | prosody child 가 패키지 `__init__` 때문에 stage 14개 모듈을 모두 import 한다 | 중복 | C | E0 | - |
| LCP-13 | orchestration | Context 의 `overlap_spans`, `speaker_spans`, `speaker_ids` 가 호출마다 diarization 전체에서 다시 계산된다 | 중복 | C | E1 | - |
| LCP-09 | orchestration | child 로 가는 오디오를 pipe 복사 대신 공유 메모리로 넘긴다 (ingest 가 처음부터 공유 블록에 할당) | 중복 | C | E1 | - |

### 5.2 모델 수명 주기와 VRAM 타임라인

**LGP: 모델 수명과 VRAM 타임라인 (quick meeting, cuda 기준)**

**타임라인.** 수치는 registry 3.5의 "reserved MB before -> after"와 GPU 동기 타이머다.

| 순서 | 모델 | device / dtype | 올라갈 때 카드 상태 | 내려가는 방식 |
|---|---|---|---|---|
| 1 | Silero VAD | CPU (TorchScript) | - | `Vad._silero_model`에 프로세스 상주 |
| 2 | ECAPA LID | cuda fp32, TF32 off 문맥 | 거의 비어 있음 | `LanguageId._classifier`에 상주 |
| 3 | pyannote seg + emb | cuda fp32, TF32 off | ECAPA | `Diarization._pyannote_pipeline`에 상주. 실행 뒤 캐시 약 1.9 GB가 reserved로 남는다(2092 MB) |
| 4a | Whisper large-v3 (detection) | fp16 | 2092 -> 3192 (pyannote 캐시 재사용) | `_idle`. 첫 route가 다른 모델이면 gc + empty_cache |
| 4b | Granite | bf16 | 134 -> 4550. 3-row step까지 4.80-4.84 GB로 **run 피크** | `_release` |
| 4c | Qwen3-ASR | bf16 | 198 -> 4094 | `_release` |
| 4d | Whisper large-v3 (catch-all) | fp16 | 218 -> 3172 | `_release` |
| 4e | aligner | bf16 | 258 -> 2012 | inline gc + empty_cache |
| 4f | Whisper 세 번째 (minority redecode, 조건부) | fp16 | stt.py:1303 | `_release` |
| 5 | DiCoW | fp16 | 258 -> 1880, 작업 중 2.3-2.6 GB | gc + empty_cache |
| 6 | AST / Laya / accent ECAPA | fp16 / laya 내부 / fp32 | 278 -> 478 (AST) | 해제 없음: stage 객체와 모듈 전역에 상주 |

**알고리즘과 비용.**
- `Stt._run_routes`는 route별 queue를 설정 순서로 비우며 한 번에 한 모델만 올린다. load 수는 "detection 1 + chunk가 있는 서로 다른 route 모델 수 + aligner + DiCoW"로 T와 무관한 고정비다. 영어 회의는 큰 load 6회 8.5 s와 release 0.92 s로 75 s의 약 12 %이고, 짧은 파일일수록 비중이 커진다.
- `_release`는 dict 삭제, `gc.collect()`, `empty_cache()`다. gc는 freeze 뒤라 싸다(STT 시작 이후 전체 0.29 s). 나머지는 segment 단위 cudaFree로 보이나 분해 측정은 없다.
- `_trim_cuda_cache`는 batched decode마다 O(1) 검사 뒤 slack이 512 MiB를 넘으면 캐시를 비운다. 호출 수는 Granite ceil(C/12), DiCoW ceil(windows/batch)로 T에 비례한다.
- `_embeddings_per_chunk`는 chunk를 16개씩 묶어 batch마다 pageable H2D, fbank, ResNet, `.cpu()` 동기를 직렬로 한다. O(T)이고 batch당 173 ms다.
- ECAPA `classify_batch`는 window당 약 316 launch로 launch-bound이며 `torch.no_grad`만 쓴다. O(L).
- 이 lens에는 초선형 항이 없다. T에 비례하는 수명 비용은 trim과 diarization의 batch별 동기뿐이다.

**headroom.** 피크는 Granite 구간이 정한다. 가중치 4412 MB에 step cache와 상주 모델이 더해진다. 규칙상 여유는 90-171 MB이고, 그 구간에 이미 쓸모가 끝난 pyannote와 LID ECAPA(reserved 134 MB 이내)가 카드에 남아 있다. 같은 프로세스의 두 번째 파일에서는 AST, Laya, accent ECAPA도 이 구간에 남는다.

**tier 사이 `empty_cache`는 필수다.** Whisper 가중치는 13-20 MB segment 단위로 캐시되므로 Granite의 더 큰 tensor가 재사용하지 못하고, Windows에서는 OOM 대신 shared memory로 넘친다. 반대로 pyannote의 큰 activation 블록은 잘 쪼개져 Whisper load가 거의 전부 재사용했다(3192 MB 중 slack 약 30 MB).

**상속되는 프로세스 전역 상태.**
- `import silero_vad`가 intra-op thread를 1로 남긴다(R41). 저장소에는 되돌리는 호출이 없다.
- pyannote는 호출할 때마다 TF32를 끈 채로 둔다. `_tf32_off`는 LID가 앞서 돌 때만 맞춘다.
- default dtype은 `_dtypelock`이 직렬화한다.

**sync 지점.** LID는 window당 4회(R64에서 20 ms로 판정), diarization은 batch당 1회, AST는 batch당 1회(feature와 이미 겹침)다. pinned / non_blocking 전송은 `_fastload`에만 있다.

**이 렌즈가 낸 후보** (상세는 6장의 해당 영역)

| ID | 영역 | 제목 | 상태 | 영향 | 정확성 | 우선순위 |
|---|---|---|---|---|---|---|
| LGP-02 | diarization | pyannote와 LID ECAPA가 쓸모가 끝난 뒤에도 Granite 피크 구간에 상주한다 (reserved 134 MB 이내) | 채택 후보 | A | E0 | P0 |
| LGP-01 | events-interaction | 같은 프로세스의 두 번째 파일부터 AST, Laya, accent ECAPA가 STT 피크 구간 내내 카드에 남는다 | 채택 후보 | A | E0 | P0 |
| LGP-07 | stt-routing | cold run에서 다음 route 모델의 checkpoint를 GPU-bound 구간에 page cache로 미리 읽는다 | 채택 후보 | A | E0 | P0 |
| LGP-10 | stt-models | 같은 repo의 WhisperProcessor를 load마다 다시 만든다 (회의당 2회, minority redecode 시 3회) | 채택 후보 | B | E1 | P1 |
| LGP-11 | stt-routing | release의 `empty_cache`를 다음 load의 processor 로드와 겹친다 | 채택 후보 | B | E0 | P1 |
| LGP-13 | stt-models | `_trim_cuda_cache`가 batch마다 캐시를 비워 같은 shape의 다음 batch가 다시 할당한다 (비용 미측정) | 채택 후보 | B | E0 | P1 |
| LGP-09 | diarization | pyannote embedding: 다음 batch의 H2D(pinned, non_blocking)와 fbank를 현재 batch의 `.cpu()` 전에 que… | 채택 후보 | B | E1 | P2 |
| LGP-14 | speaker-align | DiCoW release의 `empty_cache`는 피크를 낮추지 않는다: 여유가 확인되면 생략한다 | 채택 후보(검증 미완) | C | E0 | P2 |
| LGP-15 | diarization | ECAPA 결과의 5번째 자리가 pyannote 실행 여부에 따라 달라진다 (TF32 전역 상태 상속) | 채택 후보(검증 미완) | C | E2 | P3 |
| LGP-03 | media-vad | CPU-only 모드에서 silero import가 남긴 torch 1-thread 설정이 모든 모델 forward에 상속된다 | 조건부(E3) | S | E3 | X |
| LGP-06 | stt-routing | LGP-02로 생긴 여유에 Granite 4-row step을 넣는다 (E3, A/B 필수) | 조건부(E3) | A | E3 | X |
| LGP-08 | stt-routing | 3 chunk를 위해 Qwen3-ASR을 올렸다 내린다: 작은 route를 이미 로드될 모델로 넘기는 임계 (E3) | 기각 | C | E3 | - |
| LGP-04 | stt-routing | catch-all Whisper chunk를 idle detection Whisper로 먼저 decode하고 sparse 판정과 accept만 route 차례로… | 중복 | A | E1 | - |
| LGP-05 | speaker-align | DiCoW를 aligner의 alignment loop 동안 thread에서 미리 올린다 | 중복 | B | E1 | - |
| LGP-12 | lid-ecapa | ECAPA forward(LID, accent)가 `torch.no_grad`만 쓴다: `inference_mode`로 감싼다 | 중복 | C | E1 | - |

### 5.3 스테이지 간 중복 계산

**LXS: 단계 간 중복 계산 분석**

**결론.** 같은 파라미터로 같은 값을 두 단계가 계산하는 E0 쌍은 드물고 작다. 무거운 중간값(RMS, f0, mel, 리샘플)은 단계마다 창 길이·알고리즘·입력 구간이 달라 공유할 수 없다. 이 렌즈의 실질 이득은 (1) diar 세그먼트를 호출마다 전부 훑는 구간 질의, (2) 전체 파일 float64 사본, (3) 텍스트 단계의 반복 정렬·재토큰화에 있다. quick meeting에서는 합계 0.1 s 안팎이고, 긴 파일에서만 초 단위다.

**중간값 표 (계산 주체 → 판정).**
- 16 kHz mono float32: `ingest.py:28,82-83`이 한 번 만든다. 리샘플 5곳(`vad.py:117`, `language_id.py:160`, `stt.py:2260-2265`, `speaker_stt.py:464`, `text_metrics.py:875-882`)은 16 kHz에서 no-op이다. 포먼트용 조각별 리샘플(`voice_quality.py:600`)과 true-peak 4배(`dsp.py:733`)는 소비자가 하나다. 중복 없음.
- 전체 파일 float64 `x`: `audio_quality.py:122`, `prosody.py:147`. `dc_block(x)`는 `audio_quality.py:149`와 `prosody.py:189`가 같은 값을 계산한다. 그러나 60 s 이상에서는 prosody가 자식 프로세스(`runner.py:150`)라 공유하려면 128 KB/s를 파이프로 보내야 하고, 인라인 경로(60 s 미만)에서는 4 ms 미만이다. 공유는 제안하지 않는다.
- RMS 트랙 7개: audio_quality 25 ms(raw, blocked), prosody `f0_win`(raw, x_f0)과 30 ms(raw, x_lvl), energy VAD 20 ms(`vad.py:218`). 창 길이가 달라 E0 공유가 안 된다. 공유 가능한 것은 `frame_signal`의 패딩 사본뿐이다(LXS-02).
- f0: prosody `dsp.f0_track`(NCCF, 전체 파일 1회), simple 화자분리의 `estimate_f0_hz`(ACF, 창별, model-free 전용), voice_quality 주기 분석(조각별). 알고리즘이 달라 공유 불가.
- STFT / mel: `ecapa.py:502`(언어 ID와 억양은 창이 다름), simple 화자분리 `mfcc`, AST / Whisper / Granite / Qwen / DiCoW 각자의 특징 추출기. 같은 창과 같은 파라미터를 쓰는 쌍은 정적으로 확인되지 않았다.
- hum 주파수와 레벨 측정은 이미 공유된다.

**Context 메서드 (`base.py`).** `overlap_spans()`(182-204)는 호출마다 화자별 dict O(D), 화자별 정렬, 이벤트 2D' 정렬을 한다: O(D log D). 런당 최대 2+3S회다(prosody 1+S, interaction 1, text_metrics 억양 S + 음절 S). `speaker_spans(spk)`(206-212)는 호출마다 D 전체를 훑는다: 4S회. `speaker_ids`(168-170)는 호출마다 `sorted(set)` O(D): 8회. 모두 선형이라 60분 프로파일에서 `union_spans` 1,181회 0.086 s 수준이다.

**초선형 항.**
1. `align.py:109-116 _overlap_by_speaker`: 단어마다 D 전체, O(W·D). 60분 프로파일에서 `_overlap` 588만 회, 4.46 s. `nearest_speaker`, `_best_match`, `_cover_ratio`, `_speech_shares`도 같은 꼴이다.
2. `text_metrics.py:1090-1092 _rate_curve`: 60 s 창마다 `base` 전체를 두 번 `subtract_spans`(매번 재정렬). O(T/60 · |floor|). `:1056-1062`는 텍스트 음절 계수기가 없는 언어에서 조각마다 `overlaps` 전체를 재정렬·주사한다: O(조각 · |overlap|).
3. `interaction.py:283-293 _attach_segment_ids`: 화자별 turn × 세그먼트.
4. `interaction.py:413-419 overlaps_with`: N² (R138로 기각됨).

**전체 파일 사본.** `dsp.frame_signal`(`dsp.py:134-141`)은 호출마다 `np.pad`로 float64 전체 사본(128 KB/s)을 만든다. 런당 7회(audio_quality 2, prosody 5)다. 그중 `prosody.py:204`와 `:207`은 같은 (x_f0, f0_win, hop) 프레이밍을 두 번 만든다. 단계 정점은 x + x_lvl + 패딩 ≈ 3 × 128 KB/s·T이고, 100분이면 2.3 GB다(audio_quality는 부모, prosody는 자식).

**텍스트.** `count_syllables`(`syllables.py:186-198`)는 캐시가 없고 단어당 2회 호출된다(60분: 16,334회 = 2 × 8,167, 누적 0.598 s). `Lexicons`는 런당 최대 3개 인스턴스가 생기고(`interaction.py:382`, `text_metrics.py:368`, `stt.py:1262`) 캐시가 인스턴스별이다. 마커는 문장마다 다시 토큰화된다(`lexicons.py:305`; 60분에 `tokenize` 28,957회, `is_question` 993회).

**읽히지 않는 출력.** `ctx.f0_track_hz`와 `ctx.intensity_track_db`(`prosody.py:170-171`)는 프레임마다 Python `round`로 만들어 자식에서 부모로 피클되지만 src 안에 읽는 곳이 없다. 테스트만 읽는다.

**이 렌즈가 낸 후보** (상세는 6장의 해당 영역)

| ID | 영역 | 제목 | 상태 | 영향 | 정확성 | 우선순위 |
|---|---|---|---|---|---|---|
| LXS-03 | text | text_metrics가 창·조각마다 전체 span 목록을 subtract_spans로 재정렬·주사한다: _rate_curve와 음향 음절 경로의 남은 초선형 항 | 채택 후보 | B | E1 | P1 |
| LXS-09 | diarization | simple 화자분리의 mfcc가 창마다 DCT 행렬과 Hamming 창을 다시 만든다 (mel_filterbank만 캐시됨) | 채택 후보(검증 미완) | C | E0 | P2 |
| LXS-10 | prosody-voice | prosody가 화자마다 같은 마스크를 두 번 만들고 화자와 무관한 마스크를 S번 다시 만든다 | 채택 후보(검증 미완) | C | E0 | P2 |
| LXS-11 | text | text_metrics의 _Speech.pieces / words 프로퍼티가 접근마다 리스트를 다시 만든다 | 채택 후보(검증 미완) | C | E0 | P2 |
| LXS-05 | prosody-voice | ctx.f0_track_hz / intensity_track_db는 src에 읽는 곳이 없는데 프레임마다 Python round로 만들고 자식에서 부모로 피클한다 | 채택 후보(검증 미완) | C | E0 | P2 |
| LXS-07 | events-interaction | 화자별 세그먼트·turn 묶음을 단계마다 전체 주사로 다시 만든다: _attach_segment_ids는 화자별 turn × 세그먼트 | 채택 후보(검증 미완) | C | E1 | P2 |
| LXS-08 | events-interaction | Lexicons 인스턴스가 런당 최대 3개이고 캐시가 인스턴스별이다: 사전 항목·마커를 사용 시점마다 다시 토큰화 | 채택 후보(검증 미완) | C | E0 | P2 |
| LXS-01 | speaker-align | align의 화자 배정이 단어마다 diar 세그먼트 전체를 선형 주사한다(O(W·D)): 정렬 인덱스로 후보만 주사 | 중복 | A | E1 | - |
| LXS-04 | text | count_syllables에 캐시가 없고 단어당 두 번 호출된다: (token, lang) 메모 | 중복 | B | E1 | - |
| LXS-02 | dsp-quality | frame_signal이 호출마다 전체 파일 float64 패딩 사본을 만든다: 런당 7회, prosody 204행과 207행은 같은 프레이밍 | 중복 | B | E1 | - |
| LXS-06 | orchestration | Context.overlap_spans / speaker_spans / speaker_ids가 호출마다 diar에서 다시 계산된다: 런당 2+3S, 4S, 8회 | 중복 | C | E1 | - |

### 5.4 메모리 · 자료구조 · 직렬화

**LME: 메모리, 자료구조, 직렬화 관점의 알고리즘 분석**

**오디오 사본.** `Ingest`(ingest.py:36-107)는 블록 단위로 디코드해 `media.decode`(media.py:222-249)에서 조각 리스트를 `np.concatenate`로 한 번 합친다(순간 2배). 스테레오는 `downmix`(media.py:439-467)에서 합, 곱, `astype` 사본까지 전체 길이 float32 배열을 3개 만든다. 이후 `ctx.audio`(float32, 16 kHz, 분당 3.84 MB)는 VAD(vad.py:122), pyannote(diarization.py:453), STT(stt.py:2238-2241, 2260-2262)에서 모두 zero-copy 뷰로 쓰인다. 부모 프로세스 안에는 속도별 중복 사본이 없다. 사본은 prosody 자식 프로세스에 파이프로 보내는 1개뿐이다(_child_stage.py:67-79, 156-160).

**float64 승격.** 전체 길이 float64(분당 7.68 MB, 100분 768 MB)를 만드는 곳은 `audio_quality.py:122`, `prosody.py:147`, `dsp.dc_block`의 출력(dsp.py:193), `dsp.notch`의 출력(dsp.py:237), `dsp.frame_signal`의 `np.pad`(dsp.py:140)이다. `frame_signal`은 뷰를 돌려주지만 그 밑의 패딩 배열이 전체 길이 사본이다. `rms_db_track`, `ac_level_db_track`, `f0_track`이 부를 때마다 하나씩 생긴다(prosody 5회, audio_quality 2회). 동시에 살아 있는 전체 길이 float64는 prosody에서 3개(hum이 있으면 4개), audio_quality에서 3개다. 시간은 모두 O(T)이고 초선형 항은 없다. 나머지 승격(dsp.py:333, 670, 1036, vad.py:231, stt.py:1932, media.py:482)은 블록이나 조각 단위다.

**Context의 트랙.** `f0_track_hz`, `intensity_track_db`는 프레임마다 Python `round(float())`로 만든 리스트다(prosody.py:170-171, 분당 6,000개씩). src 안에서 읽는 곳이 없고 출력 스키마에도 없다(assemble.py:137-138은 `f0_tracks`, `loudness_short_term`만 읽는다). 그런데도 `child_writes`(prosody.py:125)에 들어 있어 pickle로 부모에게 넘어온다.

**자식 프로세스.** `Child`는 헤더 pickle과 오디오 원시 바이트를 writer 스레드로 보낸다. 응답은 `result()`가 불릴 때 비로소 읽는다(_child_stage.py:81-101). 응답이 파이프 버퍼보다 크면 자식은 `out.write`에서 막힌 채 STT 스테이지 내내 살아 있다.

**모델 수명과 CUDA.** STT 모델은 `Stt._release`(stt.py:859-867)에서 `del`, `gc.collect()`, `empty_cache()` 순으로 내려가고 DiCoW도 같다(speaker_stt.py:432-436). 그러나 LID ECAPA(language_id.py:76, 114), AST(audio_events.py:114, 168), laya(sentiment.py:49 `_AGENTS`), 억양 ECAPA(text_metrics.py:349)는 해제 코드가 없어 프로세스가 끝날 때까지 GPU에 남는다. registry의 실행 종료 시 잔류 1660 MB와 일치한다. 피크 CUDA는 Granite 로드 구간이다(reserved 134 -> 4550 MB).

**pinned 메모리.** `_fastload`는 로딩 스레드마다 16 MiB 버퍼 2개를 잡는다(_fastload.py:42, 270-280). 4스레드에 128 MB이고 torch의 host 캐시에 남는다.

**GC.** 추적 객체 약 60만 개는 STT 시작 때 한 번 수집한 뒤 freeze된다(runner.py:79-85, 281-282). 프런트의 import 구간은 기본 임계값으로 전체 수집을 반복한다. `gc.unfreeze()`는 `finally`(runner.py:314-315)에서 실행되어 `build_output`(runner.py:334), JSON 덤프, 인터프리터 종료보다 앞선다.

**assemble과 JSON.** `_speaker`는 O(S·(D+턴)), `_timeline`은 O(D+빈 수), `_transcript`는 O(N+W)이다. pydantic 객체는 `Word` W개, `Segment` N개, `ActivityFrame` T/해상도 개가 생긴다. 랩톱 프로파일(60분, cProfile, 1회, 참고용)에서 전체 74.02 s 중 표의 스테이지 합이 73.90 s이므로 ingest, assemble, runner를 합쳐 0.12 s 이하다. `model_dump_json`은 0.011 s, 1.31 MB이다. 직렬화는 병목이 아니다.

**RAM 장부(quick meeting).** 주 프로세스 4925 MB, 자식 375 MB(import 후 108 MB)이다. 오디오 19 MB, float64 한 개 38 MB, pinned 128 MB는 설명된다. 주 프로세스 피크가 어느 구간인지는 로그에 없다. 단일 모델 ASR 항목이 2263-2686 MB인데 Whisper 감지 뒤 Granite를 쓰는 ls_other는 4003 MB다. 이 가산성의 원인이 가장 큰 미해결 항목이다.

**이 렌즈가 낸 후보** (상세는 6장의 해당 영역)

| ID | 영역 | 제목 | 상태 | 영향 | 정확성 | 우선순위 |
|---|---|---|---|---|---|---|
| LME-05 | startup-load | _fastload의 pinned 버퍼를 16 MiB에서 4 MiB로 줄여 상주 pinned RAM을 128 MB에서 32 MB로 낮춘다 | 채택 후보 | A | E0 | P0 |
| LME-06 | lid-ecapa | 단발 CLI 실행에서 언어 ID 분류기를 STT 시작 전에 내려 피크 CUDA의 프런트 잔류분을 줄인다 | 채택 후보 | A | E0 | P0 |
| LME-01 | dsp-quality | frame_signal의 전체 길이 np.pad 제거와 x, x_lvl 조기 해제로 prosody/audio_quality의 float64 피크를 배열 2개로 … | 채택 후보 | A | E1 | P0 |
| LME-11 | media-vad | 스테레오 downmix의 중복 전체 길이 사본 2개를 없앤다 | 채택 후보 | B | E1 | P1 |
| LME-04 | text | 꼬리 스테이지 모델이 프로세스 수명 동안 GPU에 남는다: 같은 프로세스의 두 번째 run()에서 STT 피크가 6 GB를 넘을 수 있다 | 채택 후보 | B | E0 | P1 |
| LME-08 | orchestration | gc.unfreeze를 build_output 뒤로 옮기고 단발 CLI에서는 freeze를 유지한 채 종료한다 | 채택 후보 | B | E0 | P1 |
| LME-02 | text | laya 로드의 CPU 이중 스테이징(state dict와 모듈 복사)이 주 프로세스 RAM 피크인지 확인하고 GPU로 직접 적재한다 | 채택 후보 | B | E1 | P2 |
| LME-14 | orchestration | overlap_spans()를 스테이지당 한 번만 계산해 넘긴다 | 채택 후보 | C | E0 | P2 |
| LME-03 | stt-routing | 단계별 RSS/CUDA 장부를 만든다: 두 번째 모델을 쓰면 호스트 RAM이 약 1.3 GB 더해지는 원인이 미상이다 | 채택 후보 | C | E0 | P2 |
| LME-10 | prosody-voice | 아무도 읽지 않는 f0_track_hz, intensity_track_db 리스트를 기본으로 만들지 않는다 | 채택 후보 | C | E0 | P2 |
| LME-13 | stt-routing | 더 작은 모델로 넘어가는 전환에서 empty_cache가 필요한지 잰다: 해제 6회에 0.92 s | 기각 | C | E0 | - |
| LME-07 | orchestration | STT 시작의 freeze까지 gen2 자동 전체 수집을 멈춘다: 프런트의 import 구간이 60만 객체를 반복해서 훑는다 | 중복 | A | E0 | - |
| LME-09 | orchestration | prosody 자식의 응답을 reader 스레드로 바로 받아 자식을 STT 내내 살려 두지 않는다 | 중복 | A | E0 | - |
| LME-12 | media-vad | 입력 파일의 sha256을 디코드와 나란히 스레드에서 계산한다 | 중복 | B | E0 | - |
| LME-15 | dsp-quality | LevelMeter._true_peak가 PAD 프레임을 남기려고 블록 전체를 연결 복사한다 | 중복 | C | E0 | - |

## 6. 영역별 알고리즘 분석과 최적화 후보

영역마다 (1) 알고리즘 분석, (2) 후보 요약표, (3) 채택 후보 상세(영향 S·A·B), (4) 채택 후보(영향 C), (5) 조건부 후보(E3), (6) 기각·중복 순서다. 항목의 본문은 분석가가 쓴 그대로이고, "검증 판정"과 "2차 의견" 줄은 검증자가 쓴 그대로다. 둘이 다르면 검증자의 말이 우선한다. "검증 미완"이 붙은 항목은 분석가의 주장만 있다.

## 6.1 오케스트레이션 · Context 헬퍼 · 설정 · CLI · assemble · 스키마

### 6.1.1 알고리즘 분석

**[RUN] 러너 · Context · 설정 · CLI · assemble · 스키마**

**RUN 유닛 알고리즘 분석 (runner / Context / config / CLI / assemble / schema)**

**runner.run (runner.py:247-334).** 단계 목록을 한 번 순회하는 스케줄러다. 단계마다 `_preloads`, `_start_children`, `_runs_beside`가 `order`를 다시 훑으므로 비용은 O(단계 수^2) = 13^2 수준의 상수이고 오디오 길이 T와 무관하다. 오케스트레이션 자체의 CPU 비용은 무시할 수 있고, 값은 "무엇이 무엇과 겹치는가"에 있다. 직렬 고정 구간은 (1) `_resolve_device`(37-49)의 main thread `import torch`, (2) ingest 전체가 끝난 뒤에야 시작하는 `_start_prefetches`(290-292), (3) STT 시작 시 `gc.collect()+gc.freeze()`(79-85)다. 전방(front)은 기본 GC 임계값 그대로 약 60만 객체까지 자란다.

**전방의 임계 경로.** 5분 파일에서는 pyannote import 체인(7.8 s)이 임계 경로이고 main은 약 4 s를 기다린다. main의 전방 작업(VAD, audio_quality, language_id)은 T에 비례하지만 pyannote load는 상수이므로, T가 수 분을 넘으면 임계 경로가 main으로 뒤집힌다. 그때 load가 끝난 GPU는 diarization 차례까지 쉰다. diarization의 pyannote 경로는 `ctx.speech_regions`를 읽지 않는다(diarization.py:181-183의 simple 경로만 읽는다).

**_child_stage (42-113, 148-183).** 헤더 pickle과 오디오 원시 바이트 4·16000·T B를 pipe로 보낸다(writer thread). 자식의 답은 prosody 차례의 `result()`에서야 읽는다(87행). 답이 pipe buffer보다 크므로 자식은 `out.write`에서 막힌 채 STT + speaker_stt + align 동안 살아 있고, 오디오 사본(100분에 384 MB)과 import 108 MB를 쥐고 있다. 자식은 `pipeline/__init__` -> runner -> `stages/__init__` 경로로 14개 단계 모듈을 모두 import하고 13개 단계 객체를 만든다.

**Context 헬퍼 (base.py:168-234).** 모두 호출 때마다 재계산한다. `overlap_spans`는 O(D log D)(화자별 union 정렬 + 이벤트 정렬 + sweep)이고 한 run에 최대 2+3S회 불린다(prosody 1+S, interaction 1, text_metrics accent S + `_syllable_rates` S). `speaker_spans`는 O(D + D_s log D_s)로 최대 4S회, `speaker_ids`는 O(D)로 8회, `speaker_segments`는 O(N)으로 2S회다. `diar_segments`의 대입은 diarization.py:193 한 곳뿐이고 in-place 변경은 없다. 60분 프로파일에서 `union_spans` 1181회 0.086 s, `subtract_spans` 393회 0.082 s(다른 호출자 포함)이므로 절대 비용은 작다. `speaker_audio`와 `speaker_words`는 src, tests, bench, scripts 어디서도 불리지 않는다.

**Context의 프레임 리스트.** prosody.py:170-171이 프레임마다 Python float 리스트 두 개(`f0_track_hz`, `intensity_track_db`, 각 100·T개)를 만들고 자식 답에 pickle해 보낸다. src에는 이를 읽는 코드가 없고 tests만 읽는다. 100분에 원소 120만 개다.

**assemble (38-146).** `_speaker`는 화자마다 `diar_segments`와 `turns`를 다시 훑어 O(S·(D + turns))이고 TimeSpan을 D개 만든다. `_transcript`는 Word W개와 Segment N개를 Python `__init__`으로 하나씩 만든다. `_timeline`은 set을 ceil(T/res)개 만들고 ActivityFrame을 같은 수(100분에 6000개) 만들며, float 리스트 (1+S)·6000 원소를 검증한다. 100분 회의에서 pydantic 객체는 약 W(2-3만) + N + D + 6000개다. 60분 프로파일의 누적 목록(하한 0.082 s)에 assemble 함수가 없고 `model_dump_json`은 0.011 s(1.31 MB)이므로, assemble과 직렬화는 선형이고 0.1 s 미만이다.

**schema / config.** import 시 pydantic 클래스를 schema 47개(output.py:23-586), config 13개 만든다(부모와 자식 모두). `Config.load`는 경로가 있을 때만 yaml을 import한다. `apply_env`는 환경 변수 대입 몇 개다. `Config.model_free()`는 device를 "auto"로 두지만 configs/model_free.yaml은 `device: cpu`다.

**CLI (cli.py).** 모듈 수준의 `import typer`, 이어 `analyze` 안에서 config, media, pipeline(모든 단계 모듈)을 import한다. 입력은 하나이고 프로세스가 끝나므로 다음 파일은 import와 load를 다시 치른다. 출력은 `model_dump_json(indent=2)` 뒤 `write_text`다.

**초선형 항.** 이 유닛에는 지배적인 초선형 항이 없다. D log D 정렬이 (2+3S)회 있을 뿐이다. 긴 파일에서 의미 있는 것은 전방의 GPU 유휴와 자식의 메모리 보유 시간이다.

### 6.1.2 후보 요약표

| ID | 제목 | 상태 | 영향 | 정확성 | 공수 | 우선순위 | 기대 효과 |
|---|---|---|---|---|---|---|---|
| RUN-02 | 전방(CLI import부터 STT 시작 전까지)에서 자동 GC를 멈추고 기존 freeze 지점에서 collect + freeze + 재개한다 | 채택 후보 | A | E0 | S | P0 | registry 3.8절의 plain run 으로 다시 계산하면 STT 전 자동 수집은 전 세대 합 0.66-0.67 s 다(meeting 2.065 − 1.404, mix_de 1.719 − 1.062). freeze 의 collect 1회(0.1… |
| RUN-03 | 자식 프로세스의 답을 도착 즉시 읽어 자식이 prosody 계산 직후 종료하게 한다 (지금은 STT 내내 메모리를 쥔 채 write에서 막혀 있다) | 채택 후보 | A | E0 | S | P0 | R34 의 +321 / +284 MB 는 지표 정의상 main peak + child peak 의 합이라(prior_art.md:42) child 수명과 무관하고 이 변경으로 줄지 않는다(main 이 답 bytes 약 0.5 MB 를 더 쥘 뿐이다)… |
| LCP-01 | 여러 파일을 한 프로세스에서 처리하는 배치 모드: 둘째 파일부터 import, 상주 모델 load, 프로세스 시작/종료를 다시 내지 않는다 | 채택 후보 | S | E1 | L | P1 | 배치 모드의 둘째 파일부터 회의 약 8-10 s(front 14.26 → 약 5.9 s 의 −8.4 s 가 대부분)다. 11 s 중 시작/종료 1.3 s 는 프로세스 시작부터 재는 front 와 일부 겹치고, laya 상주분 −2.1 s 는 CUDA… |
| RUN-01 | 긴 파일: pyannote load가 끝나는 즉시 diarization의 pyannote 실행을 그 thread에서 시작해 VAD, audio_quality, … | 채택 후보 | A | E1 | L | P1 | 선형 외삽으로 100분에서 겹치는 것은 주로 CPU 단계인 VAD + audio_quality 약 68 s 와 pyannote 실행 76 s 다. 이득은 40-65 s(wall 의 약 3-4 %)로 추정한다. language_id 는 같은 기본 CU… |
| LCP-04 | laya preload 를 prosody 자리 대신 speaker_stt 시작으로 옮겨 DiCoW encoder 의 GPU 대기 안에 넣는다 | 채택 후보 | B | E0 | S | P1 | 상한은 tail 의 audio_events 4.89 → 약 2.8 s (−2.1 s)이고, 여기서 laya tokenizer 의 GIL 점유 1.0-1.6 s 가 DiCoW 의 Python 구간에 떨어지는 만큼과 capture 보호 lock 의 대기… |
| LCP-07 | ingest 를 `import torch` 와 prefetch 뒤에 직렬로 두지 않는다: probe 가 통과하면 decode 와 겹친다 | 채택 후보 | B | E0 | S | P1 | quick suite 는 0 이거나 약간 손해다. mp3 ingest 가 0.16-0.24 s 뿐이고, R10 의 v1torch(torch 만 thread 에서 import)는 meeting +0.66 s, mix_de +0.10 s 였다. 긴 오디… |
| LME-08 | gc.unfreeze를 build_output 뒤로 옮기고 단발 CLI에서는 freeze를 유지한 채 종료한다 | 채택 후보 | B | E0 | S | P1 | (a) unfreeze 를 뒤로 옮기는 부분은 LCP-12 와 같다(meeting 0, 100분 0.15-0.4 s). (b) 종료 시 수집 생략은 60만 객체 walk 1-3회, 회당 0.15-0.18 s 로 fresh CLI wall 0.15-0… |
| RUN-06 | CLI 종료 비용: 출력 기록 뒤 `gc.freeze()`로 종료 시 전체 수집을 건너뛰거나, 진입점 wrapper에서 flush 후 `os._exit`한다 | 채택 후보 | B | E0 | S | P1 | 상한은 기록의 'start-up and exit 1.3 s'에서 interpreter 시작분을 뺀 값이다. (a)는 종료 시 전체 수집 2-3회 x 약 0.07 s(freeze 전 1.40 s / 19회 기준) = 0.15-0.25 s, (b)는 모… |
| RUN-07 | 단계 레지스트리의 eager import: 자식은 prosody만 쓰는데 14개 단계 모듈을 모두 import하고, 부모는 tail 전용 모듈을 전방 앞에서 i… | 채택 후보 | B | E0 | M | P2 | (1) GPU run의 wall은 0이다. 자식의 import 1.75 s / 108 MB 중 numpy, scipy, pydantic을 뺀 순수 Python 단계 모듈 몫(추정 0.1-0.4 s, 5-20 MB)만큼 자식 CPU와 true peak… |
| LME-14 | overlap_spans()를 스테이지당 한 번만 계산해 넘긴다 | 채택 후보 | C | E0 | XS | P2 | 실행당 `overlap_spans` (2+3S)회가 3회(prosody, interaction, text_metrics 각 1회)로 준다. 100분 회의에서 30-100 ms, 60분 model-free에서 10 ms 안팎, quick meeting… |
| RUN-13 | `import typer`(및 그것이 끌어오는 click, rich)가 모든 CLI 실행의 맨 앞 직렬 구간에 있다: 측정 후 조치 | 채택 후보 | C | E0 | XS | P2 | rich가 즉시 import되는 typer 버전일 때만 0.05-0.2 s(typer + click + rich의 통상 import 시간 중 rich 몫)이고, 이미 지연 import하는 버전이면 0이다. 측정 전에는 알 수 없다. |
| RUN-09 | 읽는 곳이 없는 프레임 단위 Python 리스트 `f0_track_hz`, `intensity_track_db`를 매 run 만들고 자식 답에 pickle해 보… | 채택 후보 | C | E1 | S | P2 | 100분에서 자식 CPU 0.3-0.6 s(임계 경로 밖이라 wall 0), 부모 RAM 약 38 MB -> 9.6 MB(prosody 자리 이후 구간이라 측정된 peak는 아니다), 부모의 응답 unpickle 약 0.03 s다. 응답 크기는 거의… |
| RUN-10 | Context의 diarization 파생값(`speaker_ids`, `overlap_spans`, `speaker_spans`)을 `diar_segments… | 채택 후보 | C | E1 | S | P2 | 100분 회의에서 30-130 ms(`overlap_spans` 1회 2-5 ms x 14-26회), quick meeting은 1 ms 미만으로 추정한다. LME-14를 먼저 넣으면 이 memo가 더 주는 것은 `overlap_spans` 1-2회… |
| RUN-15 | 단계가 선언하지 않은 필드를 읽는다: `_check_order`와 `_BESIDE`의 join 판정이 실제 의존을 모른다 | 채택 후보 | C | E0 | S | P2 | 속도 이득은 0 이다. 현재 순서에서는 `_Beside.needed_by` 와 `_runs_beside` 의 판정이 그대로다. 순서를 바꾸는 변경(RUN-01 등)의 안전 전제로만 값이 있다. |
| RUN-08 | 자식에게 오디오를 pipe 복사 대신 공유 메모리로 넘긴다 (자식의 float32 사본 4·16000·T 바이트 제거) | 채택 후보 | C | E1 | M | P3 | 캠페인 지표(main PeakWorkingSetSize + child peak 의 합)로는 공유 page 가 양쪽에 잡혀 0 이다. 실제 물리 메모리는 child 생존 구간에 분당 3.84 MB(5분 19 MB = 회의 peak 의 0.4 %, 10… |
| RUN-12 | schema 47개와 config 13개 pydantic 클래스를 import 시점에 모두 build한다 (자식은 그중 10개 안팎만 쓴다) | 기각 | C | E0 | XS | - | 측정된 적이 없어 확인 불가다. wall로 나올 수 있는 것은 main이 pyannote를 기다리는 구간에 처음 쓰이는 몇 class(AudioQuality, TimeSpan, LanguageInfo 등)의 build분(수 ms 추정)뿐이고, 나머지… |
| RUN-14 | `Config.model_free()`가 device를 "auto"로 둬서 모델 없는 run이 torch를 import하고 출력에 "cuda"를 적는다 (con… | 기각 | C | E3 | XS | - | 제품 경로는 0 s다. torch가 있는 기계에서 model-free 테스트만 골라 돌릴 때 프로세스당 한 번 약 2.1 s(MSI의 torch import)가 전부다. |
| RUN-11 | assemble: Word, Segment, ActivityFrame, TimeSpan을 Python `__init__`으로 하나씩 만드는 대신 dict로 모아… | 기각 | C | E1 | S | - | 60분 model-free profile에서 assemble 함수는 모두 누적 0.082 s 미만(cProfile 포함)이고, 줄어드는 것은 객체당 Python __init__ 호출분뿐이라 100분에서 약 0.01-0.02 s, quick meeti… |
| RUN-04 | 여러 입력을 한 프로세스에서 처리하는 CLI 경로 (import와 VAD, LID, pyannote load를 파일마다 다시 치르지 않는다) | 중복 | S | E1 | M | - | 배치 모드의 둘째 파일부터만이다: front 14.26 → 약 6 s 와 종료분으로 회의 약 8-10 s(80.5 s 의 10-12 %), mix_de 약 8 s(37 s 의 약 20 %)다. STT 구간의 모델 load 는 파일마다 release … |
| LME-07 | STT 시작의 freeze까지 gen2 자동 전체 수집을 멈춘다: 프런트의 import 구간이 60만 객체를 반복해서 훑는다 | 중복 | A | E0 | S | - | STT 전 자동 수집 0.66 s 중 gen2 몫이 약 0.45-0.5 s 다(young 의 전방 몫을 0.15-0.2 s 로 추정). run 당 0.4-0.5 s, suite 2.4-3 s 다. RUN-02 와 같은 비용이므로 합산하지 않는다. |
| LME-09 | prosody 자식의 응답을 reader 스레드로 바로 받아 자식을 STT 내내 살려 두지 않는다 | 중복 | A | E0 | S | - | RUN-03 과 같다: 승인 지표(main peak + child peak 의 합)로는 0 이고, 실제 동시 peak 은 child 잔류분(5분 약 130-200 MB, 100분 500 MB 이상)이 일찍 풀리는 만큼 줄 수 있으나 main peak… |
| LCP-05 | JSON 을 쓴 뒤 interpreter 종료 절차를 건너뛰는 빠른 종료 (CLI 진입점 한정) | 중복 | B | E0 | S | - | 상한은 R11 의 시작 + 종료 1.3 s 중 종료분이고 둘을 나눠 잰 값이 없다. `os._exit` 로 빠지는 것은 Python finalization(약 60만 객체의 full collection, module 정리, thread join)뿐이… |
| RUN-05 | prefetch를 ingest의 probe 직후에 시작한다 (decode, downmix, sha256을 pyannote import 체인과 겹친다) | 중복 | B | E0 | S | - | 5분 항목에서 0.05-0.15 s다: ingest 0.16-0.24 s(R30 순차 arm)에서 probe와 callback 이전 구간, main의 GIL 점유분을 뺀 값이 상한이고, pyannote chain이 임계 경로이며 main에 약 4 s… |
| LCP-12 | `gc.unfreeze()` 가 assemble 과 JSON 직렬화보다 먼저 실행된다 | 중복 | C | E0 | XS | - | quick meeting 은 0 이다. STT 이후 순증 객체가 약 2.8만 개라 gen2 발동 조건(순 할당 약 7만 개)에 못 미친다. 100분 파일은 출력 트리가 10만-15만 객체로 추정되어 full collection 1-2회, 회당 0.1… |
| LCP-11 | prosody child 가 패키지 `__init__` 때문에 stage 14개 모듈을 모두 import 한다 | 중복 | C | E0 | S | - | child import 1.75 s / 108 MB 중 빠지는 것은 runner, 나머지 stage 13개, text.*, laughter, media 분량뿐이고 numpy, scipy, pydantic schema, config 는 남는다. sta… |
| LCP-13 | Context 의 `overlap_spans`, `speaker_spans`, `speaker_ids` 가 호출마다 diarization 전체에서 다시 계산된다 | 중복 | C | E1 | S | - | 랩톱 60분 프로파일에서 diarization 파생 호출은 `union_spans` 1181회 중 약 40회뿐이고 `subtract_spans`의 누적에는 그 안의 union이 이미 들어 있어 0.17 s 상한은 과대다. D가 수천인 100분 회의에… |
| LXS-06 | Context.overlap_spans / speaker_spans / speaker_ids가 호출마다 diar에서 다시 계산된다: 런당 2+3S, 4S, 8회 | 중복 | C | E1 | S | - | D가 수천인 100분 회의에서 `overlap_spans` 1회 2-5 ms x (2+3S) = 30-130 ms 가운데 정렬 몫만 줄고, fingerprint 생성 O(D)가 호출마다 남는다. quick meeting은 1 ms 미만이다. `spe… |
| LCP-09 | child 로 가는 오디오를 pipe 복사 대신 공유 메모리로 넘긴다 (ingest 가 처음부터 공유 블록에 할당) | 중복 | C | E1 | M | - | 캠페인의 peak_rss_mb 는 main PeakWorkingSetSize + child peak 의 합이고(prior_art.md:42) 공유 page 는 두 working set 에 모두 잡히므로 이 지표로는 0 이다. 실제 물리 메모리로는 c… |

상태별: 채택 후보 15, 기각 3, 중복 10 (합계 28)

### 6.1.3 채택 후보 상세 (영향 S · A · B)

#### RUN-02 · 전방(CLI import부터 STT 시작 전까지)에서 자동 GC를 멈추고 기존 freeze 지점에서 collect + freeze + 재개한다
- **등급**: 영향 A · 정확성 E0 · 공수 S · 우선순위 P0 · 분류 redundant-work · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/runner.py:62-85,272-315; src/audioanalizer/cli.py:30-33`
- **현재 동작**: `_freeze_gc`는 STT 시작 시점 이후의 수집만 줄인다. 그 전에는 기본 임계값(700, 10, 10)으로 import와 load가 약 60만 객체를 만드는 동안 수집이 계속 돈다. freeze가 있어도 run 전체에서 gen2가 19회 0.72-0.88 s, gen0 + gen1이 0.37-0.45 s이고 STT 이후 몫은 0.29 s다 [R35, R42]. 즉 STT 전에 gen2만 약 0.43-0.59 s가 GIL을 쥔 채 쓰인다. 전방은 GIL에 묶인 한 구간이다 [R4].
- **제안**: `cli.analyze` 첫 줄(무거운 import 전)과 `run()` 시작에서 `gc.isenabled()`이면 `gc.disable()`한다. `_freeze_gc`에서 `gc.collect(); gc.freeze(); gc.enable()` 순으로 재개한다. STT 단계가 없는 단계 목록, 조기 종료, 예외에서는 `run()`과 `analyze`의 finally에서 원래 상태로 복원한다. `AUDIOANALIZER_GC_FREEZE=0`이면 아무것도 바꾸지 않는다. 대안 arm으로 `gc.set_threshold(50000, 20, 100)`을 같이 측정한다.
- **기대 효과**: registry 3.8절의 plain run 으로 다시 계산하면 STT 전 자동 수집은 전 세대 합 0.66-0.67 s 다(meeting 2.065 − 1.404, mix_de 1.719 − 1.062). freeze 의 collect 1회(0.15-0.18 s)는 남으므로 run 당 0.45-0.65 s, suite 6항목에 2.7-3.9 s(약 1 %)다. 상한 0.9 s 는 과하다. young 수집 0.4 s 의 대부분은 STT 이후 몫이다. (분석가 원추정: STT 전 gen2 0.43-0.59 s와 young 수집 일부(최대 0.4 s의 대부분이 import 구간)를 더해 run당 약 0.4-0.9 s로 본다. 모든 항목에 해당하므로 quick suite에서 2.5-5 s다. 측정 필요.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 수집 시점만 바뀌고 계산은 같다. 참조 계수로 죽는 객체는 그대로 즉시 해제된다. 출력은 구성상 동일하다.
- **잃을 수 있는 것**: 전방에서 생긴 순환 쓰레기(예외 traceback이 잡은 CUDA 텐서 등)가 STT 시작의 collect까지 남아 전방의 RAM과 CUDA가 늘 수 있다. peak는 STT와 tail에서 나므로 영향이 없을 것으로 보이나 peak CUDA(±4 MB 기준)는 확인해야 한다. pytest의 CliRunner 경로에서 복원을 빠뜨리면 테스트 프로세스의 GC가 꺼진 채 남는다.
- **검증 방법**: tests/test_gc_freeze.py에 'run 전후 gc.isenabled()와 임계값 동일, STT 시점 frozen > 1000, 출력 on/off 동일'을 추가한다. `gc.callbacks` timer로 세대별, 구간별 수집 시간을 재고 fresh CLI A/B(meeting, mix_de 3회)로 wall, peak RAM, peak CUDA를 본다.
- **선행 기록**: R35(ADOPTED: STT 시점 freeze), R42와 open lead 18(남은 수집 비용, 미해결). 전방의 GC 정지는 기록에 없다. (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 수치 인용은 맞고 전방 GC 정지는 registry 에 없다. 계산은 그대로라 출력은 E0 다. 손실 후보는 메모리뿐이다. 100분 파일은 전방이 약 3분인데, `gc.disable()` 이면 그동안 생긴 순환 쓰레기(예외 traceback 이 잡은 텐서 등)가 STT 시작의 collect 까지 남는다. diarization 의 GPU 실패 재시도 경로는 `_empty_cuda_cache` 만 부르고 collect 가 없다. 그래서 LME-07 의 gen2 만 끄는 형태를 기본 arm 으로 하고, 전부 끄는 것은 import 구간(ingest 끝까지)으로 한정한 arm 으로 비교한다. STT 가 실행 중 CUDA 여유 메모리를 읽어 결정하는 곳이 있는지는 확인 불가라 peak CUDA 와 출력 동일을 A/B 로 본다. `run()` 과 `analyze` 의 finally 에서 원래 상태(isenabled, threshold)를 복원하고 CliRunner 경로를 테스트한다. stt 가 없는 단계 목록에서는 끄지 않는다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 없을 것으로 예상(테스트 필요). 독립 추정: analyze 한 번에 0.45-0.65 s 다. 3.8절 plain run: meeting 0.216 + 0.196 + 1.653 = 2.065 s 중 STT 이후 1.404 → STT 전 0.661 s(r2: 2.050 − 1.378 = 0.672), mix_de 1.719 − 1.062 = 0.657 과 1.813 − 1.140 = 0.673 이다. freeze run 은 1.096 − 0.285 = 0.811, 1.113 − 0.286 = 0.827 이므로 freeze 의 명시적 collect 약 0.15-0.17 s 는 남는다. 상한 0.66 s, meeting 80.5 s 의 0.6-0.8 %, mix_de 37 s 의 1.2-1.8 % 다. quick suite 는 analyze 항목이 meeting 과 mix_de 둘뿐이라 0.9-1.3 s / 307 s(0.3-0.4 %)이고 2.5-5 s 가 아니다. '모든 항목에 해당'은 틀리다: quick suite 의 FLEURS 3개와 ls_other 는 bench/run_asr.py:43-46 이 Vad, LanguageId, Stt 를 직접 불러 cli.analyze 와 runner.run 을 지나지 않는다(open lead 19 와 같다). 이득은 전방이 GIL 구간이라 실재하지만 작다. 출력은 수집 시점만 바뀌어 E0 이고 freeze 지점의 collect 와 충돌하지 않는다. 손실 후보는 메모리다: 5분 항목은 peak 가 collect 뒤라 영향이 없을 것으로 보이나, 100분 파일은 전방 수 분 동안 pyannote 와 audio_quality 가 만든 순환 쓰레기가 쌓이고 그 크기는 미측정이다. 쓰레기가 쥔 CUDA 블록 때문에 reserved 가 늘 수 있고 stt_models.py:204 의 empty_cache 판단(reserved − allocated)이 달라질 수 있다(출력과 무관). 30분, 100분 A/B 로 peak RAM, CUDA allocated / reserved 를 본다. gc.disable 은 프로세스 전역이므로 원래 켜져 있었을 때만 끄고 finally 에서 복원하며, stt 가 없는 단계 목록에서는 끄지 않는다. 기본 arm 은 임계값 상향(gen2 억제)으로 하고 전부 끄는 arm 은 비교용으로 둔다.
- **동일 제안(병합됨)**: LME-07

#### RUN-03 · 자식 프로세스의 답을 도착 즉시 읽어 자식이 prosody 계산 직후 종료하게 한다 (지금은 STT 내내 메모리를 쥔 채 write에서 막혀 있다)
- **등급**: 영향 A · 정확성 E0 · 공수 S · 우선순위 P0 · 분류 memory-ram · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/_child_stage.py:59-65,81-113,180-183; src/audioanalizer/pipeline/runner.py:167-176,215-235,280-284,297; src/audioanalizer/pipeline/stages/prosody.py:125-126,170-171`
- **현재 동작**: 부모는 자식의 stdout을 `result()`의 `self.proc.stdout.read()`(87행)에서만 읽고, 이는 prosody 차례(stt, speaker_stt, align 뒤)에 불린다. 자식의 답은 프레임 리스트 때문에 5분에도 수백 KB이고 Windows 익명 pipe의 기본 buffer(4 KB)를 넘으므로, 자식은 `out.write(data)`(182행)에서 막힌 채 STT 전체 동안 살아 있다. 그동안 자식은 `ctx.audio` 사본(4 B·16000·T, 100분에 384 MB), import 108 MB [R34], 결과 객체를 쥔다. R34가 받아들인 true peak RAM +6.4 %(5300 대 4979 MB), +5.8 %가 여기서 나온다.
- **제안**: `Child.__init__`에서 writer thread 옆에 reader thread(`child-stage-recv`, daemon)를 시작한다. 이 thread는 `self.proc.stdout.read()`와 `self.proc.wait()`를 수행해 bytes와 returncode를 보관한다. `result()`는 그 thread를 join한 뒤 지금과 같은 검사와 `pickle.loads`를 한다(`memoryview(out)[13:]`로 본문 복사도 없앤다). `close()`는 지금처럼 kill하고 handle을 닫으며, reader의 OSError는 답 없음(None)으로 처리한다.
- **기대 효과**: R34 의 +321 / +284 MB 는 지표 정의상 main peak + child peak 의 합이라(prior_art.md:42) child 수명과 무관하고 이 변경으로 줄지 않는다(main 이 답 bytes 약 0.5 MB 를 더 쥘 뿐이다). 실제 동시 peak 은 write 에 막힌 child 의 잔류분(import 108 MB + 오디오 19 MB + 결과: 5분에 약 130-200 MB, 100분에 500 MB 이상)이 STT 초반에 풀리는 만큼 줄 수 있으나 main peak 의 시점에 달려 있어 미측정이다. wall 이득은 없다. (분석가 원추정: 자식이 STT 시작 후 수 초(5분) 안에 사라지므로 그 뒤의 true peak RAM에서 자식 몫이 빠진다. 5분 회의에서 상한은 R34의 +321 MB / +284 MB다. 부모 peak가 자식 계산 구간과 겹치면 0이므로 측정이 필요하다. 100분에서는 유휴 자식이 구성상 384 MB(오디오) + 108 MB 이상을 STT 20여 분 내내 쥐므로 그만큼이 확실히 빠진다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 같은 바이트를 더 일찍 읽을 뿐이다. 검사, unpickle, apply는 그대로다.
- **잃을 수 있는 것**: 부모가 답 bytes(100분에 약 11-15 MB)를 prosody 차례까지 보관한다. thread 하나가 늘어난다. 속도와 출력에는 영향이 없다.
- **검증 방법**: tests/test_child_stage.py에 '부모 단계가 `result()`를 부르기 전에 `proc.poll()`이 None이 아니다'를 추가하고 기존 동등성 검사(답 float 단위 동일, 세 가지 실패 경로 fallback)를 유지한다. 부모와 자식 RSS를 100 ms 간격으로 같이 샘플링해 true peak를 A/B한다(meeting, mix_de, 긴 회의).
- **선행 기록**: R34(ADOPTED: 자식 프로세스. true peak RAM +5.8-6.4 %를 비용으로 기록). 답을 늦게 읽어 자식이 살아 있는 문제는 기록에 없다. (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 코드 사실은 확인된다: 부모는 result()(87행)에서만 stdout 을 읽고, 답에는 프레임 단위 리스트 둘(prosody.py:170-171)이 들어 있어 pipe buffer 를 넘으므로 child 는 182행 write 에서 prosody 차례까지(STT 53 s + speaker_stt 8 s) 살아 있다(pipe buffer 4 KB 는 Windows 기본값에 대한 지식이고 이번에 재지 않았다). 틀린 부분은 'R34 의 +6.4 % 가 여기서 나온다'다: 그 수치는 두 peak 의 합이라 수명과 무관하다. 따라서 이득은 100 ms 간격의 동시 RSS / private bytes 표본으로만 보이고 기존 지표로는 0 이다. 손실 탐색: 출력 바이트는 같다. 부모가 답 bytes 를 일찍 쥔다(100분 11-15 MB, main peak 의 +0.3 % 이하). close() 가 reader 가 read 중인 stdout 을 닫으면 막힐 수 있으므로 kill → reader join(timeout) → handle close 순서로 하고, reader 의 예외는 None(제자리 실행)으로 처리한다. 테스트: result() 전에 poll() 이 None 이 아니게 됨, 기존 세 실패 경로, 답 float 단위 동일.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 없을 것으로 예상(테스트 필요). 독립 추정: wall 이득은 0 s 다(답은 prosody 의 beside thread 에서 읽히고 text_metrics 전에 join 되므로 이미 가려져 있다). 기록 지표 peak_rss_mb 는 main 의 PeakWorkingSetSize + child peak 의 합(prior_art.md:42)이라 이 변경으로 0 MB 변한다. 실제 동시 점유만 준다: child 는 import 1.75 s + prosody 1.69-1.87 s = 약 3.5-4 s 뒤 write 에 막혀 STT 53.15 + speaker_stt 8.31 − 4 = 약 57 s 동안 import 108 MB + 오디오 4 B x 16000 x 300 s = 19.2 MB + 결과 = 최소 약 130 MB(상한은 child peak 321 MB)를 쥔다. 100분은 384 + 108 + 결과 = 0.5 GB 이상을 STT 내내(100 x 13.5-42.7 s = 22-71분) 쥔다. 동시 peak 감소는 main peak 가 그 구간에 있을 때만 0 ~ 130-320 MB(5분)이고 미측정이다. 가장 강한 반론은 이득의 근거다: R34 의 +6.4 % 는 두 peak 의 합이라 child 수명과 무관하고, main peak 가 tail(prosody 차례 뒤)에 있으면 동시 peak 이득도 0 이다. 100 ms 간격 동시 표본 없이는 채택 근거가 없다. 출력은 같은 바이트를 일찍 읽을 뿐이라 E0 이고 gc freeze, prefetch 와 충돌하지 않는다. 손실 시나리오는 종료 경로다: reader thread 가 BufferedReader.read() 안에서 buffer lock 을 쥐고 있을 때 kill 이 실패하면 close() 의 stdout.close() 가 막힌다(지금은 막히지 않는다). kill → reader join(timeout) → close 순서로 하고 reader 가 살아 있으면 handle 을 닫지 않는다(CPython buffered lock 동작은 기억에 근거하므로 테스트로 확인한다). 검증 계획의 '기존 테스트 유지'는 틀리다: tests/test_child_stage.py:205 는 child.proc.stdout.read(3) 으로 답을 직접 잘라 내므로 reader thread 와 경합한다. cut-answer 테스트를 다시 짜야 한다. pipe buffer 4 KB 는 미측정 지식이지만 64 KB 라도 프레임 리스트 둘이 든 답은 넘는다.
- **동일 제안(병합됨)**: LME-09

#### LCP-01 · 여러 파일을 한 프로세스에서 처리하는 배치 모드: 둘째 파일부터 import, 상주 모델 load, 프로세스 시작/종료를 다시 내지 않는다
- **등급**: 영향 S · 정확성 E1 · 공수 L · 우선순위 P1 · 분류 architecture · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/cli.py:15-68; src/audioanalizer/pipeline/runner.py:247-334; src/audioanalizer/pipeline/stages/__init__.py:20-34; src/audioanalizer/pipeline/stages/diarization.py:104-107,140-143,235-259; src/audioanalizer/text/sentiment.py:49-52,211-233; src/audioanalizer/pipeline/stages/text_metrics.py:350,384,435; src/audioanalizer/pipeline/stages/stt.py:854-861`
- **현재 동작**: `analyze` 는 `input: Path` 하나만 받고(cli.py:16) 프로세스당 `run` 을 한 번 부른다. 파일마다 import self time 6.45 s(3.6절)를 내고, front 14.26 s 중 stage 자체 일은 7.3 s 뿐이며 그 안에 pyannote load 1.4 s 가 들어 있다 [r17c#7]. laya load 2.6 s 는 tail 의 audio_events 를 2.78 → 4.89 s 로 늘리고 [R37, R34], 프로세스 시작/종료에 1.3 s 가 든다 [R11]. stage 객체는 이미 프로세스 수명 싱글턴(`DEFAULT_STAGES`, runner.py:253)이라 pyannote, ECAPA, Silero, AST, laya 를 다음 `run` 에서 재사용하게 작성되어 있다.
- **제안**: `analyze` 가 입력 여러 개를 받거나 `batch` 하위 명령(출력은 폴더)을 두어 같은 프로세스에서 `run` 을 차례로 부른다. 파일 사이 정리는 다음과 같다. (1) LCP-03 의 CUDA 상주 모델 처리. (2) `TextMetrics._accent_calibrated` 초기화(LCP-14). (3) `Stt._release_idle()` 은 이미 있다(stt.py:519). (4) `gc.unfreeze` 는 이미 run 끝에 있다(runner.py:314-315). (5) 둘째 파일부터 `Diarization.ahead()` 가 None 이라(diarization.py:140-142) language ID 는 diarization 뒤 TF32 off 상태에서 돈다. R31 설계상 같은 값이다. 단일 파일 경로는 바꾸지 않는다.
- **기대 효과**: 배치 모드의 둘째 파일부터 회의 약 8-10 s(front 14.26 → 약 5.9 s 의 −8.4 s 가 대부분)다. 11 s 중 시작/종료 1.3 s 는 프로세스 시작부터 재는 front 와 일부 겹치고, laya 상주분 −2.1 s 는 CUDA 상주를 풀지 않으면 peak CUDA 규칙과 충돌해 LCP-03 조건부다. 단일 파일 CLI 와 quick suite 는 0 이다. (분석가 원추정: 둘째 파일부터 meeting 기준 front 14.26 → 약 5.9 s (7.3 − load 1.4)로 −8.4 s, laya 상주로 audio_events −2.1 s, 시작/종료 −1.3 s 다. 합쳐 약 11 s / 80.5 s (약 14 %)이고, mix_de 는 37 s 중 약 8-9 s 다. 첫 파일과 단일 파일 CLI 는 이득이 없다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 파일마다 같은 연산을 같은 순서로 하지만 프로세스 전역 상태(TF32 플래그, torch thread 수, 전역 RNG, CUDA allocator, stage 캐시)가 첫 파일과 다를 수 있다. 'N번째 파일의 출력 == 새 프로세스의 출력'을 테스트로 증명해야 한다.
- **잃을 수 있는 것**: 상주 모델이 다음 파일의 STT peak 에 겹치면 peak CUDA 규칙을 어긴다(LCP-03 이 선행 조건). allocator 단편화로 reserved peak 이 오를 수 있다. 한 파일의 OOM 이나 실패가 다음 파일에 남을 수 있고 RAM 이 누적될 수 있다.
- **검증 방법**: quick 6개와 긴 meeting 하나를 (a) 새 프로세스로 각각, (b) 한 프로세스에서 두 가지 순서로 돌려 시간 필드와 created_at 을 뺀 JSON 이 같은지 본다. 파일별 `torch.cuda.max_memory_allocated`, reserved, RSS peak 을 비교한다. 타이머는 driver wall 이다.
- **선행 기록**: R9, R10 (한 파일 안의 warm import 는 GIL 때문에 기각됐다. 여기서는 겹치는 대신 둘째 파일부터 import 자체가 없다), R42, 6절 19번 (검증: 일부 선행)
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 가능 · 판정 가드 조건부 유지. 대부분 확인된다. 확인 불가: [r17c#7] 의 7.3 s / 1.4 s, AST 의 재사용 여부(`_release_idle` 의 정의는 stt.py:854 다). 제안의 정리 목록에 빠진 손실 시나리오가 둘 있다: `_load_pyannote` 의 캐시 경로(diarization.py:235-237)가 load 때의 경고를 다시 내지 않아 둘째 파일의 warnings 가 새 프로세스와 다르고, `_LOAD_ERRORS`(sentiment.py:229-230)가 OOM 을 기억해 뒤 파일의 sentiment 가 빠진다. 6 GB 카드에서는 단편화로 cuDNN workspace 할당이 실패하면 알고리즘이 바뀔 수 있어 값 동일은 테스트로만 말할 수 있다(Whisper sampling 은 호출마다 재시드라 안전하다). PeakWorkingSetSize 는 프로세스 수명 값이라 파일별 peak RAM 은 표본으로 재야 하고, 큰 파일 뒤의 작은 파일은 새 프로세스 대비 +10 % 를 넘을 수 있다. 가드: 파일 사이 상태 초기화(경고 replay, `_LOAD_ERRORS`, `_accent_calibrated`, CUDA 상주 모델), 같은 stem 의 출력 이름 충돌 처리, 두 순서의 JSON 동일 + 파일별 CUDA peak reset 비교. 단일 입력 경로는 손대지 않는다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 가능. 독립 추정: 둘째 파일부터 meeting 기준 약 8.4-9.6 s / 80.5 s(10-12 %)다. front: [r17c#7] 의 단계 자체 일은 diarization 3.76-3.81 + VAD 0.76-0.78 + LID 2.12-2.42 = 6.6-7.0 s 이고 audio_quality 0.36-0.40 과 ingest 0.16-0.5 를 더하면 7.2-7.9 s 다. 14.26 − 7.2..7.9 = 6.4-7.1 s 다(finding 의 8.4 s 는 이 둘을 뺀 값이다). tail: audio_events 5.06 → 2.77 = −2.3 s 는 AST 와 laya 가 CUDA 에 상주할 때의 값이고, STT 전에 내리면 AST 재적재 0.2 + laya .to(cuda) 0.35 가 돌아와 약 −1.7 s 다. 시작/종료 1.3 s 중 시작분은 front 에 이미 들어 있어 종료분 0.3-0.8 s 만 더한다. 단일 파일과 첫 파일은 0 이다. 코드에서 파일 사이로 새는 상태를 구체적으로 찾았다. (1) diarization.py:212-213 은 GPU 실패 뒤 pipeline 을 CPU 로 옮기고 _pyannote_device 를 cpu 로 남기므로 다음 파일은 경고 없이 CPU 로 돈다(느리고 수치가 다르다). 235-237 의 캐시 경로는 load 경고를 재생하지 않는다. (2) text_metrics.py:384 는 _accent 가 431-433 에서 일찍 return 하면 이전 파일의 같은 speaker id 값(_accent_calibrated)을 읽어 group_relative 가 달라진다. (3) sentiment._LOAD_ERRORS 는 한 번의 OOM 을 기억한다. (4) audio_events._tagger 와 sentiment._AGENTS 는 새 프로세스에서는 STT 뒤에 load 되지만 배치에서는 다음 파일의 STT peak 에 CUDA 에 상주한다. peak 4836 MB 에 headroom 이 90-171 MB 라 내리지 않으면 peak CUDA 규칙 위반이 확실하다. ROW_BUDGET 은 상수(stt_models.py:464)라 여유 메모리로 batch 구성이 바뀌지는 않고, Whisper sampling 은 호출마다 재시드한다(1138-1144). 그 밖의 전역 RNG 소비자와 Silero 내부 state 초기화는 확인 불가다. 가드: 파일 사이 상태 초기화 목록, STAGE_FAILED / BACKEND_FALLBACK / CUDA 오류가 한 번이라도 나면 남은 파일은 새 프로세스로 처리, 두 순서의 JSON 동일 테스트, 파일별 CUDA peak 와 RSS 표본(큰 파일 뒤 작은 파일의 peak RAM +10 % 초과 가능). 단일 파일 경로는 손대지 않는다.
- **동일 제안(병합됨)**: RUN-04

#### RUN-01 · 긴 파일: pyannote load가 끝나는 즉시 diarization의 pyannote 실행을 그 thread에서 시작해 VAD, audio_quality, language_id와 겹친다
- **등급**: 영향 A · 정확성 E1 · 공수 L · 우선순위 P1 · 분류 concurrency · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/runner.py:88-127,275-308; src/audioanalizer/pipeline/stages/diarization.py:85-87,95-143,160-193,200-222,262-277,445-476`
- **현재 동작**: `Diarization.prefetch`는 load만 thread에서 하고, 실행(`_run_pyannote`)은 main이 vad -> audio_quality -> language_id(_AHEAD)를 마친 뒤 자기 차례에 한다. 5분 회의에서는 main이 load를 약 4 s 기다리므로 손해가 없다. 그러나 main의 전방 작업은 T에 비례하고(회의 5분 기준 VAD 3.0 s, audio_quality 0.36-0.40 s, language_id 2.1 s [R30, R31]) load는 상수(ingest 뒤 약 6 s)이므로, T가 수 분을 넘으면 load가 끝난 GPU가 diarization 차례까지 쉰다. pyannote 경로는 `ctx.speech_regions`를 읽지 않는다. 읽는 곳은 simple 경로 `simple_diarization(ctx.audio, ctx.sample_rate, ctx.speech_regions, ...)`(181-183)뿐이다.
- **제안**: backend가 pyannote이고 `ctx.duration_sec`가 임계값(측정으로 정한다. main 전방 작업이 load 시간을 넘는 지점, 추정 6-10분) 이상일 때만, prefetch thread가 load 직후 `_run_pyannote_or_retry`까지 수행하도록 한다. 결과 (segments, conf, warnings)는 job에 보관하고 단계 `__call__`은 join 후 이를 채택한다. simple fallback(실패 시)은 지금처럼 단계 자리에서 `speech_regions`로 수행한다. 전제 세 가지를 코드로 강제한다. (1) TF32: 조기 실행이 살아 있는 동안 `_tf32_off`의 finally가 flag를 되돌리지 않게 한다(language_id의 `ahead` context는 off로 남긴다. pyannote가 어차피 off로 남긴다). (2) `torch.set_num_threads`: Silero import가 1로 바꾼 뒤에만 실행을 시작한다(`silero_vad`가 `sys.modules`에 있음을 확인. energy VAD면 조건 없음). 오늘과 같은 thread 수 상태에서 pyannote의 CPU 연산이 돌게 한다. (3) warnings는 job에 모아 단계 자리에서 순서대로 낸다. 임계값 미만에서는 현재 경로를 그대로 둔다.
- **기대 효과**: 선형 외삽으로 100분에서 겹치는 것은 주로 CPU 단계인 VAD + audio_quality 약 68 s 와 pyannote 실행 76 s 다. 이득은 40-65 s(wall 의 약 3-4 %)로 추정한다. language_id 는 같은 기본 CUDA stream 에서 pyannote 의 batch(173 ms) 뒤에 줄을 서므로 겹쳐도 거의 진행하지 못한다. 5분보다 긴 파일의 시간 측정이 하나도 없어(open lead 1) 확인 불가다. (분석가 원추정: 측정 필요. 선형 가정으로 100분에서 main 전방은 약 50-110 s, diarization 실행은 약 76 s(3.8 s/5분)다. 현재는 합이고 제안은 max이므로 약 40-70 s(오디오 1분당 0.4-0.7 s), 긴 회의 wall의 약 2-5 %가 줄 것으로 본다. 5분 항목은 변화가 없다(경로 불변).; 근거 유형: 측정 필요)
- **무손실 근거**: 같은 pipeline, 같은 오디오, 같은 kernel이고 시작 시각만 다르다. 단 TF32 flag와 torch thread 수는 process 전역이므로 위 전제 (1)(2)를 지켜야 bit-identical이며, 이는 diar_segments, 임베딩 hash, language confidence 동등성 테스트로 증명한다.
- **잃을 수 있는 것**: 전방에서 pyannote와 ECAPA가 GPU에 동시에 올라가 전방 CUDA 사용량이 합이 된다(STT peak 4.8 GB보다는 아래일 것이나 측정 필요). VAD의 worker 4개와 pyannote의 Python launch가 GIL과 CPU를 나눠 각 단계 시간은 늘 수 있다(R30의 bg-loop 사례). 전제 (1)(2)를 어기면 E3가 된다.
- **검증 방법**: 30분, 100분 회의로 A/B한다(opt-base-full [R152]). 조기 실행 on/off에서 diar_segments, speaker_count_confidence, language 출력 전체가 동일함을 tests/test_speed_equivalence.py 형식으로 확인한다. timer는 front(프로세스 시작 -> STT)와 peak CUDA다.
- **선행 기록**: R36(SET ASIDE: 'pyannote does not read the VAD regions'), R30, R31, open lead 1과 23. 새 각도: CPU 단계를 옮기지 않고, 이미 있는 prefetch thread가 GPU 실행까지 이어 가며 길이 임계값으로 짧은 항목을 보호한다. (검증: 일부 선행)
- **검증 판정**: 사실 확인 · 이득 불명 · 손실 가능 · 판정 가드 조건부 유지. `_run_pyannote`(445-476)는 audio, sample_rate, cfg 만 읽고 speech_regions 는 simple 경로(181-183)만 읽는다. 주장은 맞다. 다만 `requires` 에는 speech_regions 가 선언돼 있어 RUN-15 가 전제다. TF32 guard 는 필수다. `_tf32_off` 가 (False, True)를 복원하면 실행 중인 ResNet 이 TF32 로 돌아 E3 가 된다. guard (2)의 `sys.modules` 검사는 race 다. 모듈 항목은 Silero 의 `set_num_threads(1)` 실행 전에 생기므로, VAD 단계가 세우는 Event 로 바꾸고 prefetch thread 안의 `torch.get_num_threads()` 가 main 과 같은지 단언한다. thread 수가 thread 별 상태인지는 확인 불가다. 손실 후보는 셋이다. 긴 파일에서 pyannote 의 작업 메모리와 audio_quality 의 float64 사본(100분에 768 MB)이 겹쳐 peak RAM 이 오른다. 임계값 바로 위 길이에서는 GPU 경합으로 오히려 느려질 수 있다. GPU 실패 시 CPU 재시도와 warning 순서가 달라질 수 있다. 10, 30, 100분 회의로 front 시간, peak RAM, peak CUDA 를 먼저 재고, diar_segments 와 language 출력의 bit 동일을 MSI 테스트로 증명한다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 가능. 독립 추정: 100분에 약 23-41 s(오디오 1분당 0.23-0.4 s, wall 의 0.5-2.5 %)이고 전부 외삽이다. finding 의 VAD 3.0 s 는 new4-new7 시절 값이고 new12 측정 [r17c#7] 은 VAD 0.76-0.78, audio_quality 0.36-0.40, LID 2.12-2.42, pyannote 실행 3.76-3.81 s 다. x20 하면 VAD 15.4 + aq 7.6 + LID 42-48 + 실행 76 = 약 144 s 다. GPU 실행과 진짜로 겹치는 것은 CPU 일 VAD + aq = 23 s 뿐이고, LID 는 같은 GPU 에서 둘 다 launch-bound 라 겹쳐도 0-40 %(0-18 s)다. 손익분기는 VAD + aq 0.23 s/분 x T > load 6 s 에서 T = 약 26분(LID 포함 0.68 s/분이면 약 9분)이다. 가장 강한 반론은 TF32 가드가 시간 순서에 기대는 점이다: cache 가 차가워 load 가 늦으면 LID 가 먼저 _tf32_off 에 들어가 (False, True)를 잡고, pyannote 가 시작한 뒤 LID 의 finally 가 cuDNN TF32 를 다시 켜 ResNet 이 TF32 로 돈다(E3). 조기 실행 모드에서는 LID 를 앞당기지 않고 join 뒤 제자리에서 돌리는 형태가 안전하다(R31 상 같은 값이고 이득의 대부분인 CPU 23 s 는 남는다). thread 수: torch 의 OpenMP thread 수는 thread 마다 첫 병렬 연산 때 초기화되는 것으로 기억한다(확인 필요: prefetch thread 안에서 Silero import 전후의 torch.get_num_threads()). 맞다면 sys.modules 검사로는 부족하고, CPU-only 모드는 conv 의 thread 수가 달라져 E3 이므로 CUDA 한정 + thread 안 단언이 필요하다. _run_pyannote_or_retry 는 ctx.warn(runner 의 warnings slicing 을 오염)과 _pyannote_device 를 건드리고, diarization.py:394 의 batch 마다의 warnings.catch_warnings 는 thread-safe 가 아니어서 main 의 dsp.py:263 과 경합한다(JSON 은 무관, console 과 filter 상태가 달라질 수 있다). FRONT_LOADS 는 지금처럼 load 끝에서 풀어야 Stt.prefetch 의 import 가 밀리지 않는다. 10, 30, 100분의 front 시간, peak RAM(aq 의 float64 768 MB 와 겹침), peak CUDA 측정이 선행 조건이고 diar_segments 와 language 출력의 bit 동일은 MSI 테스트로만 말할 수 있다.

#### LCP-04 · laya preload 를 prosody 자리 대신 speaker_stt 시작으로 옮겨 DiCoW encoder 의 GPU 대기 안에 넣는다
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 concurrency · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/runner.py:139-142,203-212,279; src/audioanalizer/pipeline/stages/text_metrics.py:352-358; src/audioanalizer/text/sentiment.py:55-76,211-250; src/audioanalizer/pipeline/stages/speaker_stt.py:423-436,448-458; src/audioanalizer/pipeline/stages/stt_models.py:1294-1295,1328-1329`
- **현재 동작**: `_LOAD_AT = {"text_metrics": "prosody"}` 라 laya load(2.6 s, tokenizer `from_file` 이 GIL 을 1.0-1.6 s 쥔다 [R145, 6절 17번])가 interaction 과 audio_events 옆에서 돈다. 그 결과 audio_events 가 2.78 → 4.89 s 가 되고 AST load 는 0.2 → 2.05 s 가 된다 [R37, R143]. preload 의 순이득은 약 0.5 s 다. DiCoW 는 7.02 s 중 5.08 s 가 encoder 호출 4번이다(3.3절).
- **제안**: `_LOAD_AT` 의 대상을 `speaker_stt` 로 바꾼다. speaker_stt 가 목록에 없으면 지금처럼 prosody 다. preload 조건(`any(s.text.strip() ...)`)은 첫 pass 의 `ctx.stt_segments` 로 판정한다. DiCoW 가 건너뛰어지는 파일에서는 speaker_stt 가 즉시 끝나므로 시작 시점이 지금과 사실상 같다. DiCoW 의 fp16 구성과 laya 의 구성은 지금처럼 `_dtypelock` 으로 직렬화된다.
- **기대 효과**: 상한은 tail 의 audio_events 4.89 → 약 2.8 s (−2.1 s)이고, 여기서 laya tokenizer 의 GIL 점유 1.0-1.6 s 가 DiCoW 의 Python 구간에 떨어지는 만큼과 capture 보호 lock 의 대기를 뺀다. 순이득은 meeting 한 항목에서 0-1.0 s 로 보며 나머지 5개 항목은 0 이다. 측정된 적이 없다. (분석가 원추정: DiCoW 가 도는 meeting 에서 tail −2.1 s (audio_events 4.89 → 약 2.8 s)에서 DiCoW 쪽 손실을 뺀 값이다. encoder 대기가 GIL 을 놓는 구간이면 순이득이 0.5-2 s 다. 측정 필요.; 근거 유형: 측정 필요)
- **무손실 근거**: 같은 `_agent` load 를 더 이른 시점에 시작할 뿐이다. laya 구성은 float32 라 default dtype 을 바꾸지 않고, DiCoW 의 구성과는 lock 으로 직렬화된다.
- **잃을 수 있는 것**: R142 는 AST load 를 DiCoW 옆에 두자 speaker_stt 가 8 → 11 s 로 늘었다고 적었다. 원인을 확인하지 못했으므로 같은 일이 생길 수 있다. DiCoW 의 CUDA graph capture 중에 다른 thread 가 CUDA 를 할당한다(R99 계열 위험). DiCoW 구간의 peak CUDA 에 laya 가 더해진다(전체 peak 4.8 GB 아래로 예상, 측정 필요). 첫 pass 에는 text 가 있고 DiCoW 결과가 비면 load 가 헛돈다.
- **검증 방법**: meeting 을 fresh CLI 로 3회씩 A/B 한다. stage 시간(speaker_stt, audio_events, text_metrics), driver wall, peak CUDA, 출력 동일을 본다. 먼저 DiCoW encoder 호출 중 main thread 가 GIL 을 놓는 비율을 잰다.
- **선행 기록**: R33, R37, R141, R142 (AST 를 옮긴 것이다. 여기서는 GIL 을 쥐는 laya 를 옮기고 AST 는 제자리에 둔다), R145 (검증: 기각 이력 있으나 새 각도)
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 가능 · 판정 가드 조건부 유지. 코드와 수치(R131 의 encoder 5.08 s, R143 의 AST load 2.05 s)는 맞다. 다만 R142 는 원인을 적어 두었다(AST 의 GPU forward 가 DiCoW 와 GPU 를 다퉜다). '원인 미확인'이라는 서술은 틀렸고, GIL 바운드인 laya load 를 옮긴다는 점만 새 각도다. 가장 큰 손실 시나리오는 CUDA graph capture 다. DiCoW 는 graph_decode 기본 True 로 stt_models.py:1295,1329 에서 capture 하는데 mode 인자가 없다. 기본 mode 가 다른 thread 의 cudaMalloc 을 오류로 만든다면(PyTorch 문서 기억에 의존, 이 감사에서 확인 불가) laya 의 `.to(cuda)` 가 RuntimeError 를 내고, `_agent` 가 이를 load 실패로 기억해 sentiment 가 조용히 빠진다. 지금은 capture 중에 CUDA 를 쓰는 thread 가 없다. laya.load 는 밖에서 쪼갤 수 없어서(R145) capture 와 load 전체를 한 lock 으로 직렬화해야 하고, 그러면 이득이 준다. 먼저 MSI 에서 capture mode 와 DiCoW encoder 대기 중 GIL 해제 비율을 재고, fresh CLI 3회 A/B 로 speaker_stt, audio_events, text_metrics, peak CUDA 가 어느 것도 나빠지지 않을 때만 채택한다.

#### LCP-07 · ingest 를 `import torch` 와 prefetch 뒤에 직렬로 두지 않는다: probe 가 통과하면 decode 와 겹친다
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 concurrency · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/runner.py:37-49,256-258,88-94,290-293; src/audioanalizer/pipeline/stages/ingest.py:36-87; src/audioanalizer/pipeline/stages/diarization.py:95-131; src/audioanalizer/pipeline/stages/stt.py:480-508`
- **현재 동작**: `_resolve_device` 가 main 에서 torch 를 2.2 s 동안 import 한 뒤에야(1.7-3.9 s) ingest 가 decode 한다. prefetch 는 ingest 가 끝난 뒤(4.1 s) 시작한다. 그런데 ingest 는 torch 를 쓰지 않고, `Diarization.prefetch` 와 `Stt.prefetch` 는 config 와 device 만 읽는다(오디오를 쓰지 않는다). video 입력은 Media Foundation 재인코딩과 decode, level meter 가 모두 이 직렬 구간에 들어간다.
- **제안**: run 시작 때 thread 하나가 `import torch`, device 결정, `_start_prefetches` 를 차례로 하고 main 은 곧바로 ingest 를 돈다. ingest 가 끝나면 main 이 device 결정을 join 한다. 오류 경로를 위해 prefetch 는 ingest 의 probe 와 stream 검사(ingest.py:38-47)가 통과한 뒤에만 시작한다(callback 또는 Event).
- **기대 효과**: quick suite 는 0 이거나 약간 손해다. mp3 ingest 가 0.16-0.24 s 뿐이고, R10 의 v1torch(torch 만 thread 에서 import)는 meeting +0.66 s, mix_de +0.10 s 였다. 긴 오디오는 main 경로가 임계라 상한이 torch import 2.2 s 다. 짧은 video 만 min(ingest, 8.4 s)까지 가능하다. R30 의 bg 행에서 import 옆의 ingest 가 3배(0.16 → 0.48 s) 느려졌으므로 실효는 그 30-60 % 로 본다. (분석가 원추정: front 가 min(ingest 시간, torch 2.2 s + pyannote 체인 약 6.2 s)만큼 앞당겨진다. meeting 의 mp3 는 ingest 가 0.16-0.24 s 라 0.2 s 이하다. R30 표에서 load 옆의 ingest 가 0.47-0.51 s 로 느려진 적이 있어 사실상 잡음 수준이다. 긴 파일과 video 는 수 초이며 측정 필요다.; 근거 유형: 측정 필요)
- **무손실 근거**: device 결정과 ingest 는 서로의 결과를 읽지 않는다. 각각 같은 연산이고 시작 시점만 바뀐다.
- **잃을 수 있는 것**: ingest 의 Python 비중이 크면 import 와 GIL 을 나눠 써 이득이 없다(R9, R10 의 교훈). decode 가 probe 뒤에 실패하면 daemon thread 가 import 중인 채 프로세스가 끝난다. 짧은 파일에서 느려지지 않는지 확인해야 한다.
- **검증 방법**: front sampler 로 STT 시작 시각을 본다. fresh CLI wall 을 meeting(mp3), 60분 wav, mp4 로 A/B 한다. 출력 동일, MediaError 경로의 종료 코드와 종료 시간을 확인한다.
- **선행 기록**: R8 ('prefetch 는 이미 ingest 직후'), R9, R10 (겹친 상대가 GIL 바운드 import 였다. 여기서는 decode 가 상대다), R30 (검증: 기각 이력 있으나 새 각도)
- **검증 판정**: 사실 확인 · 이득 과대 · 손실 가능 · 판정 가드 조건부 유지. 사실관계는 맞다. ingest 는 miniaudio, numpy, scipy 만 쓰고 두 prefetch 는 config 와 device 만 읽는다. '긴 파일은 수 초'는 과장이다. 긴 파일에서는 pyannote load 가 임계가 아니므로 줄어드는 것은 main 의 torch 대기 2.2 s 뿐이다. 무조건 적용하면 짧은 항목이 느려질 수 있다(R9, R10). probe 결과로 video 이거나 긴 입력일 때만 thread 경로를 타고, 그 밖에는 지금 경로를 그대로 둔다. main 은 `_run_order` 전에 device thread 를 join 해야 한다. `ahead()` 가 prefetch 의 thread 유무로 판정하므로, 빠뜨리면 language_id 의 순서가 달라진다. ingest 가 실패하면 import 중인 daemon thread 를 join 한 뒤 예외를 올려 종료 시 충돌을 막는다. 5분 mp4, 60분 wav, quick suite 의 fresh CLI wall 을 A/B 로 먼저 잰다.
- **동일 제안(병합됨)**: RUN-05

#### LME-08 · gc.unfreeze를 build_output 뒤로 옮기고 단발 CLI에서는 freeze를 유지한 채 종료한다
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 other · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/runner.py:311-315,316-334; src/audioanalizer/cli.py:53-68`
- **현재 동작**: `finally`의 `gc.unfreeze()`가 약 60만 객체를 가장 늙은 세대로 되돌린 다음에 `assemble.build_output`(334행)이 pydantic 객체를 만들고, cli가 `model_dump_json`과 파일 쓰기를 하고, 인터프리터가 종료된다. 종료 과정의 `PyGC_Collect`와 모듈 정리 뒤의 수집이 이 객체를 전부 다시 훑는다. 긴 파일에서는 build_output 도중에도 전체 수집이 한 번 걸릴 수 있다.
- **제안**: unfreeze를 run()의 맨 끝(build_output 뒤, 예외 경로 포함)으로 옮긴다. run()에 단발 실행 스위치(기본 꺼짐)를 추가해 cli.analyze만 켠다. 켜지면 unfreeze를 건너뛰고 프로세스가 그대로 종료한다. API 기본 동작과 tests/test_gc_freeze.py의 '실행 뒤 frozen 0'은 그대로다.
- **기대 효과**: (a) unfreeze 를 뒤로 옮기는 부분은 LCP-12 와 같다(meeting 0, 100분 0.15-0.4 s). (b) 종료 시 수집 생략은 60만 객체 walk 1-3회, 회당 0.15-0.18 s 로 fresh CLI wall 0.15-0.5 s 추정이며 모든 항목에 든다. registry 의 '시작과 종료 1.3 s' 안의 일부라 그 이상은 될 수 없고, RUN-06 / LCP-05 와 같은 비용이므로 중복해 더하지 않는다. (분석가 원추정: 새 프로세스 CLI wall에서 전체 수집 1-3회, 약 0.15-0.5 s가 준다(registry의 freeze 전 수치 1.40 s를 수집 횟수로 나눈 회당 약 0.15 s 기준). 측정 필요. 프로세스 안 타이머(`processing_time_sec`)에는 보이지 않는다.; 근거 유형: 정적 추정)
- **무손실 근거**: 수집 시점만 바뀐다. 출력 객체와 JSON 바이트는 같다.
- **잃을 수 있는 것**: 단발 모드에서 frozen 순환 객체의 종료 시 finalizer가 불리지 않는다. 임시 폴더는 ingest의 with 블록이, 자식 프로세스는 runner의 finally가 이미 정리하므로 남는 것은 OS가 회수하는 자원뿐이다.
- **검증 방법**: opt-cliwall 방식으로 새 프로세스 3회의 프로세스 전체 wall(드라이버 wall과 종료 시간)을 전후 비교한다. JSON 동일성과 test_gc_freeze의 기존 검사를 유지한다.
- **선행 기록**: R42(unfreeze가 finally에 있음), open lead 14(프로세스의 시작과 종료 1.3 s 미검토) (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 코드 위치는 맞다. interpreter 종료 때 full collection 이 60만 객체를 다시 훑는다는 것은 CPython 동작에 대한 추정이고 이 감사에서는 확인 불가다. 종료 시간은 따로 측정된 적이 없다. (b)는 RUN-06 의 'gc.freeze 로 종료 수집 건너뛰기'와 같은 변경이므로 둘 중 하나만 넣는다. 손실 후보는 tests/test_cli.py 의 CliRunner(프로세스 안 호출)다. `analyze` 가 스위치를 켜면 pytest 프로세스가 frozen 인 채 남으므로, 스위치는 실제 진입점 wrapper 에서만 켠다. 그 경우 pyproject 의 entry point 가 바뀌어 MSI 재설치가 필요하다. 출력 JSON 은 종료 전에 write 와 flush 가 끝나고(cli.py:59,67-68), 자식 프로세스는 runner 의 finally 가 닫으므로 finalizer 가 빠져서 잃는 출력은 없다. 프로세스 전체 wall(driver wall 이 아니다)을 3회씩 A/B 해서 먼저 잰다.
- **동일 제안(병합됨)**: LCP-12

#### RUN-06 · CLI 종료 비용: 출력 기록 뒤 `gc.freeze()`로 종료 시 전체 수집을 건너뛰거나, 진입점 wrapper에서 flush 후 `os._exit`한다
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 import-startup · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/cli.py:52-68,124-125; pyproject.toml:75-76; src/audioanalizer/pipeline/runner.py:311-315`
- **현재 동작**: `run()`의 finally가 `gc.unfreeze()`로 전부 되돌린 뒤 프로세스가 끝난다. 인터프리터 종료는 60만 개 넘는 객체에 대한 최종 수집, 모듈 해체, torch와 CUDA 해체를 거친다. 기록은 '프로세스의 시작과 종료 1.3 s'를 미검토로 남겼다 [R11, open lead 14]. src에는 atexit 등록이 없고 ingest의 임시 폴더는 context manager로 이미 닫힌다(ingest.py:51).
- **제안**: (a) 안전한 형태: `analyze`가 출력 기록과 echo를 마친 뒤 `gc.freeze()`를 한 번 부른다(O(1)). 종료 시의 수집이 영구 세대를 건너뛴다. (b) 큰 형태: console script를 `audioanalizer.cli:main`으로 바꾸고, `main()`이 `app()`의 SystemExit 코드를 받아 stdout과 stderr를 flush한 뒤 `os._exit(code)`한다. `AUDIOANALIZER_FAST_EXIT=0`으로 끌 수 있게 한다. `app` 자체(CliRunner 테스트)는 그대로 둔다. 둘을 별도 arm으로 측정한다.
- **기대 효과**: 상한은 기록의 'start-up and exit 1.3 s'에서 interpreter 시작분을 뺀 값이다. (a)는 종료 시 전체 수집 2-3회 x 약 0.07 s(freeze 전 1.40 s / 19회 기준) = 0.15-0.25 s, (b)는 모듈 해체까지 더해 0.3-1.0 s로 추정한다. 모두 미측정이고 fresh CLI wall에만 나타난다. (분석가 원추정: 측정 필요. '출력 기록 시각 -> 프로세스 종료' 구간이 대상이다. (a)는 최종 수집 1-2회, (b)는 종료 구간 전체를 없앤다. fresh CLI wall에서 항목당 0.1-0.8 s로 추정한다.; 근거 유형: 측정 필요)
- **무손실 근거**: JSON은 이미 기록되고 닫힌 뒤다. 계산과 출력 바이트는 같다.
- **잃을 수 있는 것**: (b)는 제3자 패키지의 atexit 처리기와 표준 종료 절차(logging.shutdown, non-daemon thread join)를 건너뛴다. coverage와 profiler 데이터가 유실되고 exit code 전달을 잘못 구현할 수 있다. (a)는 위험이 사실상 없다.
- **검증 방법**: PowerShell `Measure-Command` wall에서 `processing_time_sec`와 import 시간을 빼 종료 구간을 잰다(meeting, mix_de 3회). exit code 0과 2, stdout 출력 모드, `-o` 모드의 바이트 동일을 테스트한다.
- **선행 기록**: R11과 open lead 14(시작과 종료 1.3 s, 미검토) (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 확인된 사실: console script는 `audioanalizer.cli:app`(pyproject.toml:76)이고, run()의 finally가 unfreeze한 뒤 종료하며, src에 atexit 등록이 없고 thread는 모두 daemon이며 ingest 임시 폴더는 with 블록이다. 틀린 부분: (a)를 `analyze` 안에 두면 '위험이 사실상 없다'가 아니다. CliRunner(tests/test_cli.py:19)나 이 함수를 부르는 상주 프로세스가 영구 세대에 고정된 채 남고, tests/test_gc_freeze.py:93,102,119의 `get_freeze_count() == 0` 단언이 테스트 순서에 따라 깨진다. 그러므로 (a)와 (b) 모두 새 진입점 `main()` 안에만 둔다(console script와 `__main__` 블록 둘 다 교체). (b)의 guard: SystemExit code의 None/int/str 처리, 그 밖의 예외는 일반 종료 경로, stdout과 stderr flush(scripts/second_pc/analyze_on_msi.ps1:93은 `2>&1 |` pipe로 받는다), analyze 성공 경로에만 적용, `AUDIOANALIZER_FAST_EXIT=0`, MSI의 실제 run에서 제3자 atexit 등록 목록과 %TEMP% 잔여물 비교다. 종료 구간은 따로 잰 적이 없으므로(확인 불가) '출력 기록 시각 -> 프로세스 종료'를 먼저 잰다. 영구 세대가 종료 시 수집에서 빠진다는 것은 CPython 3.11-3.13에 대한 내 지식이며 여기서 실행해 확인하지 못했다. (a)는 LME-08, (b)는 LCP-05와 같은 변경이므로 한 항목으로 합친다.
- **동일 제안(병합됨)**: LCP-05

#### RUN-07 · 단계 레지스트리의 eager import: 자식은 prosody만 쓰는데 14개 단계 모듈을 모두 import하고, 부모는 tail 전용 모듈을 전방 앞에서 import한다
- **등급**: 영향 B · 정확성 E0 · 공수 M · 우선순위 P2 · 분류 import-startup · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/__init__.py:1-2; src/audioanalizer/pipeline/runner.py:33; src/audioanalizer/pipeline/stages/__init__.py:3-34; src/audioanalizer/_child_stage.py:38-39,155,161-164; src/audioanalizer/cli.py:31-33`
- **현재 동작**: `audioanalizer.pipeline.base`나 `...stages.prosody`를 import하면 `pipeline/__init__` -> `runner` -> `stages/__init__`이 실행되어 14개 단계 모듈(stt.py, stt_models.py, text_metrics와 text.*, media와 miniaudio 등)을 import하고 `DEFAULT_STAGES`의 객체 13개를 만든다. 자식(`_child_stage.main` 161-164행)도 이를 그대로 치른다(자식의 import 1.75 s, 108 MB [R34]). 부모에서는 '자기 모듈 1.7-1.98 s'가 미검토로 남아 있고 [open lead 14], 전부 임계 경로(pyannote 체인 시작 전)에 있다.
- **제안**: (1) `pipeline/__init__.py`와 `stages/__init__.py`를 PEP 562 `__getattr__`로 바꿔 `run`, `Context`, `Stage`, `DEFAULT_STAGES`를 첫 접근 때 만든다. 자식은 base, config, schema, prosody, dsp, voice_quality만 import하게 된다. (2) 부모는 `-X importtime`으로 단계 모듈별 시간을 잰 뒤, STT 이후에만 쓰는 모듈(speaker_stt, align, interaction, audio_events, text_metrics와 text.sentiment, main_speaker, assemble)이 유의하면 `stt-imports` thread 뒤(diarization의 GPU 실행 옆, FRONT_LOADS 뒤)에서 import한다. 이때 `_check_order`용 name, requires, provides만 가벼운 표로 먼저 둔다.
- **기대 효과**: (1) GPU run의 wall은 0이다. 자식의 import 1.75 s / 108 MB 중 numpy, scipy, pydantic을 뺀 순수 Python 단계 모듈 몫(추정 0.1-0.4 s, 5-20 MB)만큼 자식 CPU와 true peak RAM, 그리고 model-free 60 s 이상 run의 wall이 준다. (2)는 '자기 모듈 1.7-1.98 s' 중 tail 전용 순수 Python 모듈 몫이라 0.1-0.3 s를 넘기 어렵다. 모두 미측정이다. (분석가 원추정: 측정 필요. (1)은 자식의 시작 1.75 s와 108 MB 중 불필요한 단계 모듈 몫(wall에는 무영향, 자식 CPU와 true peak RAM 감소)이다. (2)는 1.7-1.98 s 중 tail 전용 몫만큼 전방이 줄며, 모든 항목에 해당한다.; 근거 유형: 측정 필요)
- **무손실 근거**: 같은 모듈이 같은 내용으로 import되고 시점만 다르다. (1)은 자식이 쓰지 않는 모듈을 건너뛸 뿐이다.
- **잃을 수 있는 것**: (2)는 배경 import이므로 R6(순환 import 중 부분 초기화 모듈)과 R9, R10(GIL만 나눔)의 위험이 있다. GPU 대기 구간(diarization 실행, STT)에서만 하고 실패하면 단계 자리에서 다시 import해야 한다. `from audioanalizer.pipeline.stages import DEFAULT_STAGES`를 쓰는 외부 코드는 그대로 동작한다.
- **검증 방법**: tests/test_front_imports.py 형식으로 '자식 프로세스의 sys.modules에 stt, text_metrics, media가 없다'와 '`DEFAULT_STAGES`의 내용과 순서가 동일'을 확인한다. MSI에서 `python -X importtime -c "import audioanalizer.pipeline"`로 모듈별 시간을 재고 fresh CLI wall을 A/B한다.
- **선행 기록**: open lead 14(자기 모듈 import 미검토), R9와 R10(warm import 기각), R34(자식 import 1.75 s) (검증: 기각 이력 있으나 새 각도)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 사실 확인: `pipeline/__init__` -> runner:33 -> `stages/__init__`이 단계 모듈 14개(+ stt_models, text.*, media/miniaudio)를 import하고 객체 13개를 만든다. 자식에서는 161행이 아니라 155행의 `pickle.loads(head)`가 config와 DiarSegment를 풀면서 이미 이 체인을 탄다. (1) PEP 562는 E0이지만 guard가 필요하다: `DEFAULT_STAGES`를 `__getattr__` 안에서 직접 만들면 두 thread가 동시에 접근할 때 singleton이 두 벌 생길 수 있으므로 별도 하위 모듈(import lock) 안에서 만들고, `from ...stages import DEFAULT_STAGES, assemble`(runner:33과 tests 7개 파일)의 동작, 내용과 순서 동일, 자식 sys.modules에 stt/text_metrics/media가 없음을 테스트한다. 'wall 무영향'은 GPU run에만 맞다: model-free나 STT가 짧은 run(60 s 이상)에서는 자식 시작이 임계 경로다. (2) 배경 import는 R4/R6/R9/R10이 기각한 형태의 변형이고(prior_art 표시는 이 부분에 해당), 단계 모듈의 import 실패가 시작 시점에서 수십 초 뒤로 늦춰지며 requires/provides 표가 이중 관리가 된다. importtime으로 tail 전용 몫이 0.3 s 이상임을 확인하기 전에는 계획에 넣지 않는다. (1)은 LCP-11과 같은 변경이므로 합친다.
- **동일 제안(병합됨)**: LCP-11

### 6.1.4 채택 후보 (영향 C: 미세 최적화 · 코드 건강)

#### LME-14 · overlap_spans()를 스테이지당 한 번만 계산해 넘긴다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/base.py:182-223; src/audioanalizer/pipeline/stages/prosody.py:158-165,244; src/audioanalizer/pipeline/stages/text_metrics.py:420,1039-1040; src/audioanalizer/pipeline/stages/interaction.py:101`
- **내용**: `Context.overlap_spans()`는 부를 때마다 화자별 union과 이벤트 정렬을 다시 한다(O(D log D)). `speaker_pieces(spk, exclude_overlap=True)`가 화자마다 이를 다시 부른다. prosody에서 1+S회, text_metrics에서 약 2S회, interaction에서 1회로 실행당 2+3S회 정도 같은 값을 계산한다. → `speaker_spans`와 `speaker_pieces`에 선택 인자 `overlap=`을 추가한다. prosody와 text_metrics의 `__call__`이 한 번 계산한 값을 넘긴다. 인자가 없으면 지금처럼 계산한다.
- **효과와 무손실 근거**: 실행당 `overlap_spans` (2+3S)회가 3회(prosody, interaction, text_metrics 각 1회)로 준다. 100분 회의에서 30-100 ms, 60분 model-free에서 10 ms 안팎, quick meeting은 1 ms 미만으로 추정한다. (정적 추정) / 같은 `diar_segments`에서 같은 함수가 낸 같은 값을 재사용한다. 스테이지 실행 중에는 `diar_segments`가 바뀌지 않는다.
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 구성상 없음 · 판정 유지. 코드와 일치한다: prosody는 162행 1회 + 244행 S회, text_metrics는 420행(억양 backend가 켜졌을 때만 최대 S회)과 1040행(transcript가 있는 화자당 1회), interaction은 1회다. 지역 변수로만 넘기므로 낡은 값, vars 비교, thread 경쟁이 생길 여지가 없고 자식, beside, model-free 경로에 같은 코드가 돈다. guard: `overlap=`을 주지 않으면 지금과 같은 계산, 준 경우의 결과 동일 테스트, text_metrics에서는 필요할 때 한 번만 계산(transcript도 억양 모델도 없는 run에 새 호출이 생기지 않게 lazy), prosody는 pool submit 전에 한 번 계산해 넘긴다. LXS-06의 `sorted(nuclei)` 한 번 계산도 여기에 합친다. 이득이 작으므로 다른 text_metrics 수정과 같은 arm에 묶고 60분 model-free 프로파일의 호출 수로 확인한다. memo 계열(RUN-10)과는 대안 관계이며 이쪽을 우선한다.

#### RUN-13 · `import typer`(및 그것이 끌어오는 click, rich)가 모든 CLI 실행의 맨 앞 직렬 구간에 있다: 측정 후 조치
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 import-startup · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/cli.py:9-11; pyproject.toml:22-23`
- **내용**: cli.py는 모듈 수준에서 typer를 import한다. pyproject는 `typer>=0.12`만 요구한다. typer 버전에 따라 `import typer`가 rich와 그 traceback 모듈을 즉시 import한다. 이 시간은 프로세스 시작 1.3 s [R11]에 섞여 있고 따로 잰 적이 없다. → MSI에서 `python -X importtime -c "import audioanalizer.cli"`로 typer, click, rich의 몫을 잰다. 0.1 s 이상이면 rich를 늦게 import하는 typer 버전(MIT)으로 올리는 것을 먼저 검토한다. 도움말과 오류 메시지 형식이 바뀌지 않는지 확인한 뒤에만 적용한다.
- **효과와 무손실 근거**: rich가 즉시 import되는 typer 버전일 때만 0.05-0.2 s(typer + click + rich의 통상 import 시간 중 rich 몫)이고, 이미 지연 import하는 버전이면 0이다. 측정 전에는 알 수 없다. (측정 필요) / 분석 경로와 JSON에는 닿지 않는다. CLI 틀의 import 시점만 다르다.
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. cli.py:9의 모듈 수준 `import typer`는 맞다. 다만 pyproject.toml:23이 `rich>=13.7`도 직접 요구하고, lock 파일이 없어 MSI에 설치된 typer 버전은 확인 불가다. 내 기억으로는 typer 0.17부터 rich_utils를 늦게 import하므로(확인 불가) 최근에 만든 venv라면 이미 그 상태여서 이득이 0일 수 있다. 버전 하한을 올리는 조치는 MSI에서의 pip 설치(환경이 바뀌어 기존 측정과의 비교 기준이 달라짐)와 `--help`/오류 출력 모양 변경을 뜻하므로 사용자 승인과 출력 비교가 전제다. RUN-07의 `-X importtime` 측정에서 typer/click/rich 줄을 함께 읽는 측정 항목으로만 유지하고, 0.1 s 미만이면 닫는다.

#### RUN-09 · 읽는 곳이 없는 프레임 단위 Python 리스트 `f0_track_hz`, `intensity_track_db`를 매 run 만들고 자식 답에 pickle해 보낸다
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/pipeline/stages/prosody.py:125-126,170-171; src/audioanalizer/pipeline/base.py:132-133; src/audioanalizer/_child_stage.py:87-96,171-182; tests/test_child_stage.py:39-59,71,83-89; tests/test_speed_equivalence.py:386-388`
- **내용**: `ctx.f0_track_hz = [None if math.isnan(v) else round(float(v), 2) for v in tr.f0_hz]`와 `intensity_track_db`가 프레임마다(100·T개씩) numpy 스칼라를 하나씩 꺼내 round한다. src에는 이 두 필드를 읽는 코드가 없다(assemble은 `f0_tracks`와 `loudness_short_term`만 쓴다). tests만 읽는다. 100분이면 원소 120만 개이고 자식 CPU 약 0.4-0.6 s, pickle 약 11 MB다. 부모는 float 객체 120만 개(약 38 MB)를 run 끝까지 쥔다. 60분 프로파일의 `builtins.round` 212만 회 중 72만 회가 여기서 나온다. → Context에 원시 배열(`tr.f0_hz`, `tr.intensity_db`, float64)을 싣고, `f0_track_hz`와 `intensity_track_db`는 지금과 같은 원소식(`None if isnan else round(float(v), 2)`)을 접근 때 적용하는 얇은 sequence(len, index, slice, iter, list와의 `==`)로 바꾼다. `child_writes`는 배열을 넘긴다(pickle protocol 5, NaN 포함 bit 그대로). `Child.result`는 `memoryview(out)[13:]`로 본문 복사를 없앤다.
- **효과와 무손실 근거**: 100분에서 자식 CPU 0.3-0.6 s(임계 경로 밖이라 wall 0), 부모 RAM 약 38 MB -> 9.6 MB(prosody 자리 이후 구간이라 측정된 peak는 아니다), 부모의 응답 unpickle 약 0.03 s다. 응답 크기는 거의 그대로다(리스트 pickle 약 10.8 MB 대 raw 9.6 MB). inline prosody(60 s 미만)에서는 5 ms 이하다. (정적 추정) / JSON 출력에는 이 필드가 없어 출력은 동일하다. 필드를 읽으면 원소마다 같은 연산을 같은 순서로 적용하므로 값이 같다(`np.round`로 바꾸면 Python `round`와 달라질 수 있으므로 쓰지 않는다).
- **검증 판정**: 사실 부분 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. src에 두 필드를 읽는 코드가 없다는 것과 원소 수, 메모리 산수는 맞다(JSON 출력에는 없어 출력은 E0다). 틀린 부분은 'tests는 len, index, slice, list()만 쓴다'이다: tests/test_child_stage.py:47의 `_canon`은 `isinstance(x, list | tuple)`로 내려가 float의 bit를 비교하므로 사용자 정의 sequence는 `return x`로 빠져 bit 단위 검사가 조용히 약해지고, test_speed_equivalence.py:388은 tuple `==`로, test_prosody.py:399는 numpy 정수 index로 읽는다. 그래서 proxy sequence 대신 원시 배열을 싣고 첫 읽기에 지금과 같은 원소식으로 진짜 list를 만들어 cache하는 방식이 안전하다(type이 list 그대로다). guard는 원시 배열을 child_writes에 넣어 `_canon`의 ndarray 분기로 bit 비교하는 것, `vars(ctx)`를 쓰는 테스트(83-89행)를 맞추는 것, 배열이 큰 base의 view면 복사해 수명을 늘리지 않는 것, np.round를 쓰지 않는 것이다. wall 이득은 없으나 RUN-03/LME-09(응답을 STT 중에 미리 읽음)를 채택하면 부모가 STT의 peak 구간에 쥐는 양을 줄이므로 함께 넣는다.

#### RUN-10 · Context의 diarization 파생값(`speaker_ids`, `overlap_spans`, `speaker_spans`)을 `diar_segments` 대입 시 무효화하는 memo로 바꾼다
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 caching · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/pipeline/base.py:168-234; src/audioanalizer/pipeline/stages/prosody.py:160-165,244; src/audioanalizer/pipeline/stages/interaction.py:83,101; src/audioanalizer/pipeline/stages/text_metrics.py:373,378,392,420,655,1040; src/audioanalizer/pipeline/stages/main_speaker.py:55; src/audioanalizer/pipeline/stages/assemble.py:41,65,170`
- **내용**: 호출마다 재계산한다. `overlap_spans`(O(D log D))는 run당 최대 2+3S회 불린다(prosody.py:162 1회, :244의 `speaker_pieces(exclude_overlap=True)` S회, interaction.py:101 1회, text_metrics.py:420 최대 S회, :1040 S회). `speaker_spans`는 최대 4S회, `speaker_ids`(O(D) set + 정렬)는 8회다. `diar_segments`의 대입은 diarization.py:193 한 곳이고 in-place 변경(append, sort, 원소 수정)은 src에 없다. `speaker_audio`(225-228)와 `speaker_words`(233-234)는 src, tests, bench, scripts 어디서도 불리지 않는다. → Context에 `_memo: dict`(dataclass `field(default_factory=dict, repr=False, compare=False)`)를 두고 `__setattr__`에서 이름이 `diar_segments`이면 새 dict로 교체한다(비우지 않고 교체해서 `copy.copy`로 만든 `_Beside` 사본과 섞이지 않게 한다). `speaker_ids`, `overlap_spans()`, `speaker_spans(spk, exclude_overlap)`는 키 (`이름`, 인자)로 결과를 저장하고 복사본(list)을 돌려준다. `_Beside.join`은 `_`로 시작하는 이름을 되돌려 쓰지 않는다. 'diar_segments는 교체만 한다'는 계약을 테스트로 고정한다. 쓰이지 않는 `speaker_audio`와 `speaker_words`는 제거한다.
- **효과와 무손실 근거**: 100분 회의에서 30-130 ms(`overlap_spans` 1회 2-5 ms x 14-26회), quick meeting은 1 ms 미만으로 추정한다. LME-14를 먼저 넣으면 이 memo가 더 주는 것은 `overlap_spans` 1-2회와 `speaker_ids` 9회분으로 수 ms 이하다. (정적 추정) / 같은 함수의 같은 입력에 대한 결과를 재사용한다. 키가 값이 의존하는 모든 것(`diar_segments` 객체, 인자)을 덮는지는 대입 무효화와 'in-place 변경 없음' 테스트로 보장한다.
- **검증 판정**: 사실 부분 확인 · 이득 타당 · 손실 가능 · 판정 가드 조건부 유지. 확인된 것: 대입은 diarization.py:193 한 곳이고 매번 새 객체 목록이다. `speaker_audio`와 `speaker_words`는 src, tests, bench, scripts에 호출이 없다. `speaker_ids` 호출은 9곳이다(assemble.py:170 추가). 확인하지 못한 것: interaction.py:249의 `out[-1].end_sec = ...`가 `ctx.diar_segments`의 원본 원소를 고치는지 여부다(확인 불가). 원본이면 memo가 낡은 값을 내므로 채택 전에 반드시 확인한다. tests/test_prosody.py:293은 `ctx.diar_segments.append(...)`로 제자리 변경을 하므로 '교체만' 계약 테스트와 충돌하고, tests/test_child_stage.py:83은 `vars(full)`의 모든 필드를 비교하므로 dataclass 필드 `_memo`는 inline과 child에서 내용이 달라 걸린다(`_` 이름 제외 필요). LME-14(지역 변수 전달, E0)가 재계산의 대부분을 숨은 상태 없이 없애므로 LME-14를 먼저 넣고 이 항목은 선택 사항으로 둔다. 죽은 메서드 제거는 속도와 무관하므로 별도 정리 항목으로 분리한다. LCP-13과 LXS-06의 캐시 부분은 이 항목으로 합친다.
- **동일 제안(병합됨)**: LCP-13, LXS-06

#### RUN-15 · 단계가 선언하지 않은 필드를 읽는다: `_check_order`와 `_BESIDE`의 join 판정이 실제 의존을 모른다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 correctness-bug · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/pipeline/runner.py:178-179,195-200,238-244; src/audioanalizer/pipeline/stages/prosody.py:120,124-135,150-154,169; src/audioanalizer/pipeline/stages/audio_events.py:110-111,311,324-330; src/audioanalizer/pipeline/stages/stt.py:469,536`
- **내용**: prosody는 `ctx.audio_quality.hum_detected_hz`를 읽지만(150-153행) `requires`는 ("audio", "diar_segments")뿐이다. audio_events는 `ctx.turns`와 `ctx.interaction_by_speaker`를 읽고 `inter.events_in_turns`를 그 객체에 쓰지만(311, 326-329행) `requires`는 ("audio", "diar_segments"), `provides`는 ("audio_events",)다. R38에 따르면 STT도 선언하지 않은 `diar_segments`를 읽는다. 지금의 고정 순서에서는 결과가 맞지만 `_Beside.needed_by`와 `_runs_beside`는 `requires`만 보므로, 순서나 `_BESIDE`, `_IN_CHILD`를 바꾸면 조용히 다른 값(prosody가 hum을 스스로 다시 계산, 이벤트의 turn 귀속 누락)이 나온다. → 단계에 선택적 `reads: tuple[str, ...]`(있으면 쓰지만 없어도 도는 필드)를 둔다. prosody는 ("audio_quality",), audio_events는 ("turns", "interaction_by_speaker"), stt는 ("diar_segments",)다. `_Beside.needed_by`, `_runs_beside`, `_start_children`(자식 시작 전에 그 단계가 읽는 필드를 제공하는 beside job을 먼저 take_back)이 `requires + reads`를 본다. `_check_order`는 `requires`만 그대로 강제한다(사용자 단계 목록 호환).
- **효과와 무손실 근거**: 속도 이득은 0 이다. 현재 순서에서는 `_Beside.needed_by` 와 `_runs_beside` 의 판정이 그대로다. 순서를 바꾸는 변경(RUN-01 등)의 안전 전제로만 값이 있다. (정적 추정) / 현재 순서에서는 판정 결과가 같아 실행 순서와 출력이 그대로다.
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 구성상 없음 · 판정 유지. 세 가지 미선언 읽기가 모두 코드에 있다: prosody.py:150-154 의 audio_quality, audio_events.py:311,326-330 의 turns 와 interaction_by_speaker, stt.py:536 의 diar_segments. 현재 순서에서는 결과가 맞으므로 'bug'가 아니라 잠재 위험이다. 분석이 놓친 것이 둘 더 있다. prosody 가 쓰는 `ctx.frame_sec`(prosody.py:169)은 child_writes 에만 있고 provides 에 없다. audio_events 는 interaction 이 만든 객체에 `events_in_turns` 를 써 넣는데 이것도 선언이 없다. 현재 순서에서 prosody 의 provides 와 interaction, audio_events 의 requires + reads 가 겹치지 않음을 grep 으로 확인했으므로 실행 순서는 바뀌지 않는다. `_check_order` 는 requires 만 강제하게 두어야 사용자 단계 목록이 깨지지 않는다. 접근 기록 proxy 테스트는 `speaker_ids` 같은 파생 property 때문에 깨지기 쉬우니 필드 이름 단위로만 검사한다.

#### RUN-08 · 자식에게 오디오를 pipe 복사 대신 공유 메모리로 넘긴다 (자식의 float32 사본 4·16000·T 바이트 제거)
- **등급**: 영향 C · 정확성 E1 · 공수 M · 우선순위 P3 · 분류 memory-ram · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/_child_stage.py:50,67-79,156-166; src/audioanalizer/pipeline/stages/ingest.py:75-82; src/audioanalizer/media.py:447-467; src/audioanalizer/pipeline/stages/prosody.py:147; src/audioanalizer/pipeline/base.py:173-175`
- **내용**: 부모가 `memoryview(audio).cast("B")`를 pipe로 쓰고(74행) 자식이 `np.empty(shape)`에 `readinto`한다(159-160행). 자식은 계산 구간 동안 float32 사본 하나를 따로 쥔다(5분 19 MB, 100분 384 MB). 긴 파일에서는 자식의 계산 구간이 STT 초반과 겹치므로 이 사본이 true peak RAM(부모 + 자식)에 그대로 더해진다. → ingest가 `ctx.audio`를 `multiprocessing.shared_memory.SharedMemory` 블록 위의 float32 ndarray로 만든다(`mix.mono`를 그 buffer에 한 번 복사하거나 downmix 결과를 직접 쓴다). `Child`의 헤더에는 블록 이름, dtype, shape만 싣고 자식은 같은 블록을 열어 ndarray로 본다. 블록은 run의 finally에서 close와 unlink한다. 공유 메모리를 만들 수 없으면 지금의 pipe 경로로 간다.
- **효과와 무손실 근거**: 캠페인 지표(main PeakWorkingSetSize + child peak 의 합)로는 공유 page 가 양쪽에 잡혀 0 이다. 실제 물리 메모리는 child 생존 구간에 분당 3.84 MB(5분 19 MB = 회의 peak 의 0.4 %, 100분 384 MB) 줄지만, RUN-03 이 들어가면 그 구간은 계산 시간뿐이고 child 의 float64 사본(prosody.py:147, 2배 크기)은 남는다. pipe 전송 제거는 임계 경로 밖이라 GPU 모드 wall 은 0 이다. (정적 추정) / 같은 샘플 바이트를 다른 container로 넘길 뿐이다. prosody는 같은 float32 값을 읽는다.
- **검증 판정**: 사실 확인 · 이득 과대 · 손실 가능 · 판정 가드 조건부 유지. 코드 사실은 맞다. 이득은 과대다: 승인 지표는 두 프로세스 peak 의 합이라 변하지 않고(private bytes 를 따로 재야 한다), child 는 float64 사본을 어차피 만들며, RUN-03 뒤에는 사본을 쥐는 구간이 짧다. 손실 시나리오: (1) mono 입력은 downmix 가 복사 없이 돌려주므로(media.py:448) 공유 블록으로 옮기는 memcpy 가 전방 임계 경로에 생긴다(분당 약 1 ms 추정, child 가 없는 60 s 미만 run 도 낸다). (2) `close()` 는 view 가 살아 있으면 BufferError 다: `_Beside.own`, STAGE_FAILED 예외의 traceback, finally 뒤의 build_output(runner.py:334), diarization.py:453 의 zero-copy tensor. (3) Python 3.11/3.12 POSIX 의 resource_tracker 문제. 가드: 블록은 build_output 뒤에 닫고 BufferError 는 삼킨다, 부모 배열을 read-only 로 만들지 않는다(torch.from_numpy 경고), Windows 밖에서는 pipe 경로를 유지한다, 공유 경로와 pipe 경로 모두 quick suite 출력 byte 동일 + ingest timer A/B. 순서는 RUN-03 먼저다.
- **동일 제안(병합됨)**: LCP-09

### 6.1.6 기각 · 중복

- **RUN-12 · schema 47개와 config 13개 pydantic 클래스를 import 시점에 모두 build한다 (자식은 그중 10개 안팎만 쓴다)** (`src/audioanalizer/schema/output.py:23-26,32-586; src/audioanalizer/config.py:45-48,54-534; src/audioanalizer/__init__.py:10`): MSI에서 `-X importtime`으로 `audioanalizer.schema.output`과 `audioanalizer.config`의 self time을 잰다. 합이 0.05 s 이상이면 `_Model`과 `_Cfg`의 `ConfigDict`에 `defer_build=True`를 넣어 첫 사용 때 build하게 한다. 부모에서는 큰 클래스(AnalysisOutput, Speaker, Transcript 등)의 build가 assemble 시점으로 옮겨 가고, 자식은 쓰는 클래스(Voice, Formants, Affect 계열, ModelInfo, Warning, Config)만 build한다. **기각 사유**: 검증 탈락. class 수(47, 13: 각각 base 포함)와 import 경로는 맞다. 그러나 '큰 class의 build가 assemble로 옮겨 가 임계 경로를 벗어난다'는 틀렸다: assemble과 tail은 main thread의 직렬 임계 경로이고, Config 13개와 PipelineInfo, InputInfo는 부모가 prefetch 시작 전에 바로 쓰므로 미룰 수 없다. 자식은 Config를 pickle로 받아 build를 대부분 건너뛰겠지만 STT 53 s 안의 1.75 s 시작이라 wall 이득이 없다. 손실 가능성은 셋이다: 아직 build되지 않은 하위 model의 schema를 상위 class마다 다시 만들어 총 작업이 늘 수 있고(pyannote 대기가 없는 model-free, 짧은 clip, CPU-only에서는 옮기기만 하거나 느려진다), 첫 사용이 두 thread(main, stage-prosody, laya-preload)에서 겹칠 때 pydantic>=2.7 범위의 rebuild 안전성이 확인 불가이며(실패하면 STAGE_FAILED로 출력이 빠진다), schema 정의 오류가 import가 아니라 run 중에 드러난다. registry R11은 run 자체 module의 import(1.7-1.98 s)를 이름만 올렸다. `-X importtime` 측정은 RUN-13, RUN-07, LCP-11의 import 측정에 함께 넣고, defer_build 자체는 계획에서 뺀다.
- **RUN-14 · `Config.model_free()`가 device를 "auto"로 둬서 모델 없는 run이 torch를 import하고 출력에 "cuda"를 적는다 (configs/model_free.yaml은 `device: cpu`)** (`src/audioanalizer/config.py:545-557; configs/model_free.yaml:2; src/audioanalizer/pipeline/runner.py:37-49,258`): `model_free()`에 `cfg.device = "cpu"`를 넣어 YAML과 맞춘다. 이 classmethod를 쓰는 테스트와 프로파일 run이 torch가 설치된 기계에서 torch import를 치르지 않게 된다. **기각 사유**: 손실 확실. 사실은 맞다: `model_free()`는 device를 'auto'로 두고, YAML은 `device: cpu`이며, `_resolve_device`가 torch를 import한다. 그러나 `Config.model_free()`는 src, bench, scripts 어디서도 호출되지 않고(주석 두 곳뿐) tests 15개 파일 59곳과 프로파일 스크립트만 쓴다. CLI는 `Config.load`를 쓰므로 제품 이득은 0이고, MSI의 pytest 세션은 다른 테스트가 어차피 torch를 import하며, laptop에는 torch가 없어 ImportError로 바로 끝난다. 반면 GPU 기계에서 `analysis.device`가 'cuda'에서 'cpu'로 바뀌는 것은 확정된 출력 변경이어서 무손실 규칙으로는 통과시킬 수 없다. 속도 계획에서는 빼고, 'classmethod와 YAML의 불일치'라는 일관성 문제로 사용자 결정 사항에 따로 적는다.
- **RUN-11 · assemble: Word, Segment, ActivityFrame, TimeSpan을 Python `__init__`으로 하나씩 만드는 대신 dict로 모아 한 번의 `model_validate`로 만든다** (`src/audioanalizer/pipeline/stages/assemble.py:78-80,92-121,131-136`): `_transcript`가 세그먼트 dict 리스트(words는 dict 리스트)를 만들고 `S.Transcript.model_validate({"full_text": ..., "segments": [...]})` 한 번으로 검증한다. `_timeline`도 `S.Timeline.model_validate({...})` 한 번으로 한다. 검증기는 같고(같은 필드, 같은 lax 변환), 객체 생성이 pydantic-core 안에서 일어난다. `model_construct`는 쓰지 않는다(numpy 스칼라의 float 변환 검증을 건너뛰면 직렬화 결과가 달라질 수 있다). **기각 사유**: 검증 탈락. 인용한 코드는 그대로다(Word, Segment, ActivityFrame, TimeSpan을 하나씩 만든다). 동치성 자체는 성립할 것으로 본다: 지금도 instance는 재검증 없이 통과하므로 객체마다 검증은 한 번이고, 네 class에는 alias가 없으며, cli.py:56은 exclude_unset 없이 model_dump_json(indent=2, by_alias=True)를 쓴다. 그러나 이득이 0.02 s 아래라 run 시간(100분 파일은 10분 이상)에 견주면 없는 것과 같고, 생성자 keyword가 dict key로 바뀌면 정적 type 검사와 오류 위치의 명확성을 잃으며 동치 테스트 유지 비용이 생긴다. 이득이 없으므로 계획에서 뺀다.

- RUN-04 · 여러 입력을 한 프로세스에서 처리하는 CLI 경로 (import와 VAD, LID, pyannote load를 파일마다 다시 치르지 않는다) → **LCP-01**에 병합(같은 변경).
- LME-07 · STT 시작의 freeze까지 gen2 자동 전체 수집을 멈춘다: 프런트의 import 구간이 60만 객체를 반복해서 훑는다 → **RUN-02**에 병합(같은 변경).
- LME-09 · prosody 자식의 응답을 reader 스레드로 바로 받아 자식을 STT 내내 살려 두지 않는다 → **RUN-03**에 병합(같은 변경).
- LCP-05 · JSON 을 쓴 뒤 interpreter 종료 절차를 건너뛰는 빠른 종료 (CLI 진입점 한정) → **RUN-06**에 병합(같은 변경).
- RUN-05 · prefetch를 ingest의 probe 직후에 시작한다 (decode, downmix, sha256을 pyannote import 체인과 겹친다) → **LCP-07**에 병합(같은 변경).
- LCP-12 · `gc.unfreeze()` 가 assemble 과 JSON 직렬화보다 먼저 실행된다 → **LME-08**에 병합(같은 변경).
- LCP-11 · prosody child 가 패키지 `__init__` 때문에 stage 14개 모듈을 모두 import 한다 → **RUN-07**에 병합(같은 변경).
- LCP-13 · Context 의 `overlap_spans`, `speaker_spans`, `speaker_ids` 가 호출마다 diarization 전체에서 다시 계산된다 → **RUN-10**에 병합(같은 변경).
- LXS-06 · Context.overlap_spans / speaker_spans / speaker_ids가 호출마다 diar에서 다시 계산된다: 런당 2+3S, 4S, 8회 → **RUN-10**에 병합(같은 변경).
- LCP-09 · child 로 가는 오디오를 pipe 복사 대신 공유 메모리로 넘긴다 (ingest 가 처음부터 공유 블록에 할당) → **RUN-08**에 병합(같은 변경).

## 6.2 프로세스 시작 · import · 모델 로딩 인프라

### 6.2.1 알고리즘 분석

**[LDI] 프로세스 시작 · import · 로딩 인프라**

**LDI: 프로세스 시작, import, load 기반 구조**

**변수.** M = import되는 모듈 수(회의 실행 3,527개), P = sys.path 항목 수, Dn = 설치된 distribution 수, F = transformers `models/` 아래 .py 파일 수(3,247), K = checkpoint의 tensor 수(Whisper 1,259), B = checkpoint 바이트, T = 오디오 초.

**시작 경로 (cli.py, `audioanalizer/__init__.py`, runner.py).** console script가 `audioanalizer/__init__`(`_pkgmap`, `_tfimport` 설치, pydantic schema 47개 class 빌드) → `typer` → `analyze()` 안에서 config(pydantic 13개 class), media(miniaudio, scipy.signal), `pipeline`(stage 모듈 14개를 `stages/__init__.py:3-18`이 전부 import하고 `DEFAULT_STAGES` 인스턴스를 만든다)를 메인 thread에서 차례로 import한다. 그 뒤 `runner._resolve_device`(runner.py:37-49)가 `import torch`(2.1-2.2 s)를 메인 thread에서 수행하고, 그 다음에야 `t0`가 찍힌다(runner.py:259). 즉 `processing_time_sec`는 자체 모듈과 torch import를 포함하지 않는다. 비용은 O(M)이고 T와 무관하다. 프로세스당 1회이다.

**`_pkgmap`.** `environment_key()`는 sys.path 항목마다 `os.scandir` 1회, dist-info마다 `os.stat` 4회(대부분 실패)로 O(P + 4·Dn) 시스템 호출을 하고 sha256을 만든다. `packages_distributions()`의 첫 호출(= transformers import 시점)에만 지연 실행되며 JSON 1개를 읽는다. 저장분이 없으면 stdlib 계산(30,479 stat, 2.7-3.5 s)을 치른다.

**`_tfimport`.** `tree_key()`가 `models/` 트리를 scandir로 한 번 훑어 O(F) 항목을 정렬, 해시하고(프로세스당 폴더별 1회, `keys` 메모), 두 호출(prefix "models" / None)마다 JSON 파일 하나를 읽어 `_decode`로 dict[frozenset → {module: set}]을 재구성한다. O(F).

**`_tmimport`, `_dtypelock`.** O(1). meta_path finder는 대상 모듈이 import될 때까지 모든 import마다 문자열 비교 1회를 치른다(무시 가능). `_dtypelock`은 모델 construction마다 process-wide RLock 1회.

**`_fastload`.** `engaged()` 블록 안에서 `safe_open`마다 `_header`가 header JSON을 다시 parse한다(O(K)). `_read`는 tensor마다 `torch.empty`(device) 1회, seek 1회, 16 MiB 단위 `readinto` → pinned buffer → `copy_(non_blocking)`을 수행한다: O(B) 바이트, O(K) Python 호출, thread 4개 × pinned buffer 2개 = 128 MB. `finish()`가 thread별 마지막 event를 기다리고 파일을 닫는다. warm 4.5 GB/s이며 load당 남는 시간은 transformers 쪽 Python 오버헤드이다(R26). 이 경로를 쓰지 않는 loader: pyannote(lightning의 torch.load, diarization.py:305), ECAPA(`torch.load` → `load_state_dict` → `.to`: ecapa.py:1246, 1254, 1285; 복사 3회), Silero(`load_silero_vad`), laya(`laya.load`, sentiment.py:226), 각 processor/tokenizer(`from_pretrained`, GIL 보유), DiCoW의 `fddt_weights`(safetensors mmap, 작은 tensor 264개).

**`_child_stage`.** `Child.__init__`이 header를 pickle하고 `sys.executable -c _BOOT`를 띄운 뒤 writer thread가 오디오 원시 바이트 4·sr·T를 pipe로 보낸다: O(T). child는 `audioanalizer.pipeline.base`를 import하는 순간 `pipeline/__init__.py:2`의 `runner` import를 거쳐 stage 모듈 14개 전부를 import한다(1.75 s, 108 MB). `Prosody.child_worth`(prosody.py:137-141)는 diarization 유무와 길이 60 s만 본다.

**front의 구조.** ingest 뒤 `_start_prefetches`가 pyannote load thread(FRONT_LOADS 보유)와 `stt-imports` thread를 띄운다. pyannote chain import(자기 thread에서 7.8 s)가 GIL을 메인 thread의 VAD, LID와 나눠 쓰는 것이 front 14.26 s의 임계 경로이다. cyclic GC는 STT 직전 `gc.freeze` 전까지 기본 설정으로 돈다.

**원격 실행 script.** 실행마다 SSH 연결 7개(ssh 3 + scp 4, `-KeepMp3`면 8), 원격 PowerShell 기동 3회, 전체 소스 트리의 tar/gzip, 전송, 해제를 고정비로 치른다. T와 무관하다.

**super-linear 항.** 이 unit에는 없다. 모든 비용이 프로세스당 상수(O(M), O(F), O(Dn)) 또는 바이트에 선형(O(B), O(T))이다. 비용 집중점은 (1) 파일마다 반복되는 import와 초회 load(프로세스 재사용 없음), (2) front의 GIL 구간, (3) cold cache에서 thread 4개가 흩어 읽는 weight 파일, (4) 프로세스 종료 시 teardown이다.

### 6.2.2 후보 요약표

| ID | 제목 | 상태 | 영향 | 정확성 | 공수 | 우선순위 | 기대 효과 |
|---|---|---|---|---|---|---|---|
| LDI-01 | 한 프로세스에서 여러 입력을 연속 분석하는 batch 경로: 둘째 파일부터 import, CUDA 초기화, pyannote/ECAPA/Silero load를 다… | 채택 후보 | S | E1 | M | P0 | 둘째 파일부터 front가 14.26 s에서 stage 작업 약 6-7 s(R의 7.3 s에서 pyannote load 1.4 s 제외, ingest와 audio_quality 포함)로 줄어 약 7 s, 초회 Whisper load 0.77 s와 시… |
| LDI-04 | `Prosody.child_worth`가 STT backend를 보지 않아 model-free(stt none) 실행에서 child 기동이 순수한 추가 비용이 … | 채택 후보 | A | E0 | XS | P0 | stt none에서는 child 시작부터 prosody 자리까지 겹칠 일이 없어(stt.py:512-516 즉시 반환, STT segment가 없으면 align도 즉시 끝남) child 기동 1.0-1.75 s와 pipe 전송(60분 16 kHz면 … |
| LME-05 | _fastload의 pinned 버퍼를 16 MiB에서 4 MiB로 줄여 상주 pinned RAM을 128 MB에서 32 MB로 낮춘다 | 채택 후보 | A | E0 | XS | P0 | pinned 8개 x 16 MiB = 128 MB가 8 x 4 MiB = 32 MB가 되어 CUDA load가 있는 항목의 peak RAM이 최대 96 MB 준다(회의와 mix_de의 약 1.8 %, FLEURS 항목의 3.6-4.2 %). 속도는 … |
| LDI-02 | laya agent(`_AGENTS`)가 프로세스 끝까지 해제되지 않아 둘째 분석의 STT 동안 GPU에 남는다 | 채택 후보 | A | E1 | S | P0 | 측정된 항목(quick suite 6개, 파일당 프로세스 하나인 CLI)에서는 이득이 0이다. 한 프로세스가 둘째 파일을 분석할 때만 STT 구간의 CUDA 상주분이 줄어드는데, laya는 디스크에서 F16 0.60 GiB이고(registry 2절)… |
| LDI-03 | front의 import 구간 동안 cyclic GC를 멈춘다: 약 60만 객체가 쌓이는 동안 반복되는 full collection을 없앤다 | 채택 후보 | A | E0 | S | P0 | R42의 수치로 STT 이전 collector 시간은 (gen2 0.72-0.88 + gen0/1 0.37-0.45) - 0.29 = 약 0.8-1.0 s이다. freeze 직전의 full collection 1회(약 0.1 s)와 pause 해제 … |
| LDI-06 | CLI 종료의 interpreter teardown을 줄인다: 출력 기록 뒤 `gc.disable(); gc.freeze()`, console script에서는… | 채택 후보 | B | E0 | S | P1 | registry의 1.3 s는 시작과 종료의 합이고 분할은 측정된 적이 없다. 시작 몫을 빼면 종료는 1 s 미만이 상한이며, 1단계(freeze)는 종료 시 full collection 2회분인 0.1-0.4 s, 2단계(os._exit)까지 합쳐… |
| LDI-08 | `import torch`(`_resolve_device`)를 thread로 돌리고 그동안 메인 thread가 ingest를 수행한다 | 채택 후보 | B | E0 | S | P1 | quick meeting의 ingest는 3.9-4.1 s 구간의 약 0.2 s이므로 prefetch 시작이 최대 0.2 s 앞당겨진다(wall의 약 0.3 %로 A/B 잡음 아래). 긴 mp3나 Media Foundation 변환을 거치는 입력에서… |
| LDI-10 | 한 run 안에서 같은 repo의 Whisper processor를 두 번 만들지 않는다 (detection load와 route load) | 채택 후보 | B | E1 | S | P1 | 0.24 s는 cProfile 수치(R26)라 plain으로는 0.1-0.15 s로 추정한다. route용 Whisper load 1.22 s 안의 일부이고 메인 thread 임계 경로이다. Whisper가 두 번 load되는 파일(quick mee… |
| LDI-11 | analyze_on_msi.ps1의 SSH 연결 7-8회를 3회로 줄이고 코드가 같으면 sync를 건너뛴다 | 채택 후보 | B | E0 | S | P1 | 제품 파이프라인의 wall(quick suite 307 s)에는 한 푼도 들어가지 않고 laptop에서 MSI로 분석을 보내는 dev-loop에만 해당한다. 연결 7회(-KeepMp3 8회)에서 3회로 줄면 handshake 4-5회와 원격 Powe… |
| LDI-05 | cold cache에서 다음 모델의 safetensors 파일을 배경 thread가 순차 read-ahead한다 (front 동안 detection용 Whisp… | 채택 후보 | B | E0 | M | P2 | warm 실행은 0이다. cold 가산분의 근거인 9.06 대 3.42 s는 프로세스 첫 load 비용(R15: 첫 load가 둘째보다 약 3 s 김)이 섞인 값이라 디스크 몫이 아니다. NVMe 순차 2-3 GB/s와 page cache 4.5 G… |
| LDI-16 | analyze_on_msi.ps1: 작은따옴표가 든 입력 파일 이름에서 원격 script가 깨지고, 진행 메시지가 캠페인 이전 수치이다 | 채택 후보 | C | E0 | XS | P2 | 속도 이득은 0이다. 작은따옴표가 든 파일 이름에서 원격 실행이 실패하던 것이 없어지는 정확성 수정이다. |
| LDI-09 | ECAPA checkpoint load의 복사 3회를 1회로: `torch.load(mmap=True)` + `load_state_dict(assign=True… | 채택 후보 | C | E1 | S | P2 | R27의 실측(mmap된 CPU tensor를 GPU로 약 2.4 GB/s, `.to` 약 2.7 GB/s)으로 환산하면 약 84 MB짜리 embedding checkpoint 하나에서 빠지는 것은 read 25-40 ms와 memcpy 10-15 … |
| LDI-13 | prosody child가 stage 모듈 14개 전부를 import한다: `pipeline/__init__`과 `stages/__init__`의 eager i… | 채택 후보 | C | E0 | S | P2 | child는 STT 옆의 다른 core에서 돌므로 quick meeting wall 절감은 0이다. stage 모듈의 top-level import는 numpy, scipy, pydantic 외에 miniaudio, ctypes(winmf), dif… |
| LDI-14 | `_pkgmap.environment_key`: dist-info마다 `os.stat` 4회 대신 scandir 1회, metadata가 없는 sys.path … | 채택 후보 | C | E1 | S | P2 | stat 절감은 transformers를 import하는 프로세스당 0.02-0.05 s 수준이다(distribution 수가 없어 확인 불가; 폴더당 stat 4회가 scandir 1회로). sys.path[0]이 다른 script의 첫 실행 2.… |
| LDI-15 | `Config.load`의 `yaml.safe_load`(순수 Python parser)를 CSafeLoader로 | 기각 | C | E1 | XS | - | configs는 default.yaml 32줄, finetuned.yaml 85줄, model_free.yaml 18줄뿐이라 순수 Python parse가 약 2-10 ms로 추정되고 CSafeLoader로 줄어드는 것은 그 대부분인 수 ms이다. … |
| LDI-07 | pyannote import chain에서 추론에 쓰이지 않는 패키지를 `importlib.util.LazyLoader`로 지연한다 (stand-in이 아니라 … | 기각 | C | E1 | M | - | 상한은 pandas 0.31-0.46 + matplotlib 0.31-0.39 + optuna 0.09 = 약 0.7-0.9 s이지만 기대값은 0에 가깝다. lightning의 `load_from_checkpoint`가 부르는 `inspect.sta… |
| LDI-12 | prosody child를 ingest 직후 미리 띄워 기동(1.75 s)을 front와 겹치고 60 s 미만 파일에도 child를 쓴다 | 기각 | C | E1 | M | - | 60 s 이상에서는 0이다(제안도 인정). 60 s 미만에서 선기동이 주는 이득도 0에 가깝다: GPU 실행의 STT stage는 Whisper load 1.99 s만으로도 child 기동 1.75 s보다 길어서 지금처럼 STT 시작에 띄워도 기동은… |

상태별: 채택 후보 14, 기각 3 (합계 17)

### 6.2.3 채택 후보 상세 (영향 S · A · B)

#### LDI-01 · 한 프로세스에서 여러 입력을 연속 분석하는 batch 경로: 둘째 파일부터 import, CUDA 초기화, pyannote/ECAPA/Silero load를 다시 치르지 않는다
- **등급**: 영향 S · 정확성 E1 · 공수 M · 우선순위 P0 · 분류 architecture · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/cli.py:14-68; src/audioanalizer/pipeline/runner.py:62-74,247-334; src/audioanalizer/pipeline/stages/__init__.py:20-34; src/audioanalizer/text/sentiment.py:49,221-232; src/audioanalizer/pipeline/stages/stt.py:519,854-859`
- **현재 동작**: `analyze`는 입력 1개(cli.py:16)만 받으므로 파일마다 새 프로세스가 뜬다. 프로세스마다 import self time 6.45 s [r17b#19]를 치르고, front 14.26 s 중 stage 자체 작업은 7.3 s뿐이며 [r17c#7] 나머지는 import chain과 load 대기이다. 시작/종료 1.3 s [R11]와 첫 Whisper load의 초회 비용(1.99 s 대 1.22 s)이 더 붙는다. runner는 이미 다중 실행을 전제로 쓰여 있다(runner.py:72-73 "in a process that runs several analyses"; `DEFAULT_STAGES`의 stage 인스턴스가 VAD, LID, pyannote를 보유; stt.py:519 `_release_idle()`).
- **제안**: `analyze`의 `input`을 `list[Path]`로 넓힌다. 1개면 현재와 완전히 같은 동작이고, 2개 이상이면 `-o`는 폴더(없으면 각 입력 옆 `<stem>.analysis.json`)이며 파일별로 `run()`을 순차 호출하고 MediaError는 그 파일만 실패 처리한다. 매 run의 STT stage 시작에서 LDI-02의 해제를 수행해 상주 모델 집합을 새 프로세스와 같게 만든다. `analyze_on_msi.ps1`도 입력 여러 개를 한 번의 원격 호출로 넘긴다. 선택적 2단계로 같은 루프를 spool 폴더 감시 방식의 상주 프로세스(네트워크 없음, idle N분 뒤 종료, opt-in)로 확장한다.
- **기대 효과**: 둘째 파일부터 front가 14.26 s에서 stage 작업 약 6-7 s(R의 7.3 s에서 pyannote load 1.4 s 제외, ingest와 audio_quality 포함)로 줄어 약 7 s, 초회 Whisper load 0.77 s와 시작/종료 1.3 s를 더해 파일당 8-9 s(회의 75 s의 약 11 %)이다. 단일 파일 실행과 첫 파일은 0이며, quick suite 307 s의 절감은 측정 harness의 변화이지 제품 이득이 아니다. (분석가 원추정: 둘째 파일부터 front가 14.26 s(sampler 약 2 s 포함)에서 ingest 0.2 + VAD 0.77 + LID 2.1-2.4 + diarization 3.8 = 약 7 s로 줄어 5-7 s, 초회 load 0.77 s, 시작/종료 1.3 s를 합쳐 파일당 약 7-9 s(quick meeting 75 s의 약 10 %)이다. quick suite 6개를 한 프로세스로 돌리면 약 35-45 s / 307 s이다. 첫 파일은 변화 없다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 각 파일에 같은 stage 코드가 같은 입력으로 돈다. 프로세스 안에서 이월되는 상태는 TF32 flag(첫 실행의 LID도 `_tf32_off` 안에서 돈다: diarization.py:133-143), RNG(Whisper sampling은 매번 `manual_seed(WHISPER_SAMPLE_SEED)`: stt_models.py:1138-1144, 나머지 generate는 `do_sample=False`), 모델 캐시뿐이다. 파일별 JSON이 새 프로세스 결과와 같다는 것은 테스트로 증명해야 한다.
- **잃을 수 있는 것**: 둘째 파일의 peak CUDA와 peak RAM이 달라질 수 있다(allocator 단편화, `_AGENTS` 잔류: LDI-02, pinned 128 MB, 누적된 모듈). 파일 순서별로 +5 % / +10 % 규칙을 측정해야 한다. 상주 변형은 idle 중 VRAM을 점유해 MSI의 다른 GPU 작업과 충돌하므로 기본값이 될 수 없다.
- **검증 방법**: tests/test_speed_equivalence.py 방식으로 model-free 2파일 batch 출력이 개별 실행 출력과 같은지(시간 필드 제외) 검사한다. MSI에서 quick meeting과 mix_de를 [A,B], [B,A] 순서로 batch 실행해 출력 그룹 diff 0, 파일별 peak CUDA/RAM, 파일별 wall을 fresh CLI와 비교한다.
- **선행 기록**: R9, R10(같은 프로세스 안에서 import 순서만 바꾼 것이며 기각 사유 "GIL-bound import only interleaves"는 import 자체를 없애는 이 안에 해당하지 않는다), R42, open lead 19 (검증: 일부 선행)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 가능 · 판정 가드 조건부 유지. 코드 인용은 맞고 이월 상태도 확인했다: `_AGENTS`는 해제 경로가 전혀 없고(sentiment.py:49 'one load per process'), src에 `mem_get_info`가 없어 남은 GPU 메모리에 따른 분기는 없으며(ROW_BUDGET은 상수), Silero의 LSTM 상태는 호출마다 0으로 시작하고(_silero_batch.py:135-136), RNG는 모두 seed가 고정이다. 확정된 손실은 둘째 파일의 STT 동안 laya가 GPU에 남아 peak CUDA가 +5 % 규칙을 넘는 것이므로 LDI-02 없이는 채택할 수 없다. 그 밖의 손실 경로는 (1) 한 파일의 CUDA 오류가 프로세스에 남아 뒤 파일들이 전부 STAGE_FAILED가 되는 것(새 프로세스였다면 성공), (2) stage 인스턴스나 prefetch thread가 이전 run의 ctx와 오디오를 붙잡아 peak RAM이 누적되는 것, (3) 같은 stem의 출력 충돌과 `--keep-mp3` 단일 경로 덮어쓰기이다. 가드는 STAGE_FAILED가 난 뒤의 파일은 새 프로세스로 돌리고, run 뒤 ctx가 수거되는지 weakref로 검사하고, 입력 1개일 때 CLI 동작을 바이트 단위로 유지하는 것이다. 통과 조건은 MSI에서 [A,B]와 [B,A]의 출력 그룹 diff 0과 run별 peak CUDA/RAM(run마다 peak 통계 초기화)이 fresh CLI 이하인 것이며, pyannote와 cuDNN 쪽 이월 상태는 정적으로 확인하지 못했으므로 이 측정이 유일한 증명이다. 상주 프로세스 변형은 idle 중 VRAM 점유 때문에 이번 계획에서 뺀다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 가능. 독립 추정: 둘째 파일부터: front 14.26 s - (ingest 0.2 + VAD 0.77 + audio_quality 약 0.6 + pyannote run 3.8 + LID 단독 2.1-2.4 = 7.5-7.8 s) = 6.5-6.8 s, Whisper 초회 load 1.99 - 1.22 = 0.77 s, 프로세스 시작/종료 1.3 s를 더해 약 8.6-8.9 s(회의 75 s의 11-12 %)이다. tail 쪽 추가 이득(laya tokenizer의 process 캐시, AST load 경합 해소)은 근거가 없어 넣지 않는다. 단일 파일과 첫 파일은 0이다. quick suite에서는 ASR 4개 set이 run_asr 경로(open lead 19)이므로 runner를 거치는 항목은 회의와 mix_de 2개뿐이고, 따라서 '35-45 s / 307 s'는 성립하지 않으며 많아야 파일 1개분 약 9 s이고 그것도 제품 이득이 아니라 harness 변경이다. 가장 강한 반론은 해제 위치이다: runner는 `_freeze_gc()`(runner.py:281-282)를 한 뒤에 `st(ctx)`(:301)를 부르므로 stt.py:519의 `_release_idle()`과 거기에 붙일 LDI-02 해제는 freeze 뒤에 돈다. 앞 run에서 남은 모델은 그 시점에 이미 frozen이라 순환 참조가 있으면 `gc.collect()`가 회수하지 못하고 CUDA에 남으므로 해제를 freeze 앞으로 옮겨야 한다. 둘째 run에서는 pyannote load가 진행 중이 아니어서(diarization.py:106-107, `ahead`가 None) LID가 diarization 뒤에 직렬로 돌고, TF32는 pyannote가 꺼 둔 채로 시작한다: 보통은 fresh와 같지만 pyannote 호출이 건너뛰어지거나 일찍 실패하는 파일에서는 fp32 CUDA 연산(LID, accent ECAPA)이 fresh(TF32 on)와 달라질 수 있으므로(R31: confidence의 5번째 자리) run 시작마다 process-wide torch 상태(allow_tf32 두 개, default dtype, thread 수)를 fresh 값으로 맞추고 검사한다. peak CUDA는 상주 모델(laya, AST `_tagger`, `_accent_cache`)과 allocator 단편화가 headroom 90-171 MB에 걸리는데 정적으로는 증명할 수 없다: run마다 peak 통계를 초기화하고 reserved 기준으로 [A,B]와 [B,A]를 fresh와 비교하며, peak RAM은 프로세스 누적값이라 파일별로 따로 sampling해야 한다(큰 파일 뒤의 작은 파일이 +10 %를 넘는지는 확인 불가). 견고성도 나빠질 수 있다: 한 파일의 CUDA 오류나 프로세스 사망이 뒤 파일을 전부 잃게 하므로 JSON은 파일마다 즉시 쓰고, STAGE_FAILED나 CUDA 오류 뒤의 파일은 새 프로세스로 돌린다. 입력 1개일 때는 지금의 코드 경로를 그대로 유지해야 하며, analyze_on_msi.ps1은 result.json과 audio.mp3 이름이 고정이라(:84,93) 파일별 이름이 필요하다.

#### LDI-04 · `Prosody.child_worth`가 STT backend를 보지 않아 model-free(stt none) 실행에서 child 기동이 순수한 추가 비용이 된다
- **등급**: 영향 A · 정확성 E0 · 공수 XS · 우선순위 P0 · 분류 concurrency · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/prosody.py:78-80,137-141; src/audioanalizer/pipeline/runner.py:150,215-235,283-285; src/audioanalizer/pipeline/stages/stt.py:512-516`
- **현재 동작**: `child_worth`는 `bool(ctx.diar_segments) and ctx.duration_sec >= CHILD_MIN_SEC`만 검사한다. configs/model_free.yaml(stt backend none, diarization simple)로 60 s 이상 파일을 돌리면 STT stage 시작에서 child가 뜨지만 STT는 즉시 반환되고(stt.py:512-516), prosody 자리에서 `_from_child`가 `child.result()`를 기다린다. child는 겹쳐 숨을 GPU 구간이 없으므로 wall이 기동(import 1.75 s, 108 MB [r17b#24]; docstring "about a second of one core") + pipe 전송 + 계산이 되어, 같은 계산을 프로세스 안에서 하는 것보다 기동분만큼 느리다. child는 `BELOW_NORMAL_PRIORITY_CLASS`로 돌기 때문에 다른 작업이 있으면 더 밀린다.
- **제안**: `child_worth`에 `ctx.config.stt.backend != "none"` 조건을 추가한다. STT가 없으면 prosody는 지금의 fallback과 같은 경로(`_Beside` thread에서 stage를 직접 실행)로 돈다. 조건식 한 줄과 테스트만 바뀐다.
- **기대 효과**: stt none에서는 child 시작부터 prosody 자리까지 겹칠 일이 없어(stt.py:512-516 즉시 반환, STT segment가 없으면 align도 즉시 끝남) child 기동 1.0-1.75 s와 pipe 전송(60분 16 kHz면 약 230 MB)이 그대로 wall에 더해진다. model-free 2분 파일에서 약 1-1.75 s 절감이며 quick suite 항목에는 영향이 없다. (분석가 원추정: model-free 60 s 이상 실행마다 child 기동 약 1.0-1.75 s와 오디오 pipe 전송(4·sr·T 바이트)이 사라진다. laptop profile의 2분 파일은 stage 합이 약 2 s이므로 wall의 수십 %에 해당한다. 측정 필요(MSI에서 model-free 2/20/60분 wall을 조건 유무로 비교).; 근거 유형: 로그에서 유도)
- **무손실 근거**: in-process 경로는 child 결과가 같다고 이미 증명된 기준 경로이고, child가 실패할 때 쓰는 fallback과 동일한 코드이다.
- **잃을 수 있는 것**: 60분 model-free 파일에서는 prosody(47.9 s)가 메인 프로세스에서 돌며 interaction(1.04 s)과 GIL을 나눈다. 기동비 절감보다 큰지 길이별로 확인해야 한다. prosody의 float64 복사본이 다시 메인 프로세스의 peak RAM에 들어온다(child 도입 전과 같은 수준).
- **검증 방법**: tests/test_child_stage.py에 stt backend none이면 child가 뜨지 않는 검사를 추가한다. model-free 출력이 조건 전후로 같은지 tests/test_e2e_model_free.py로 확인하고, 2/20/60분 wall과 peak RAM을 측정한다.
- **선행 기록**: R34(child는 GPU-bound STT 옆에서 돈다는 전제로 채택; 60 s 미만 제외). STT가 없는 구성은 registry에 다뤄지지 않음 (검증: 일부 선행)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 가능 · 판정 가드 조건부 유지. `child_worth`가 diar_segments와 길이만 보는 것(prosody.py:141)과 in-process 경로가 child 실패 때의 fallback과 같은 코드(runner.py:171-173)임을 확인했다. 그러나 조건을 `stt.backend != "none"` 하나로 두면 손실이 가능하다. (1) stt none이면서 audio_events가 AST(GPU)인 구성에서는 prosody가 다시 tail의 GIL을 잡는다(R34: audio_events 2.78 -> 4.22 s). 이 경우 child를 유지해야 하므로 조건에 `audio_events.backend == "none"`(과 laughter)을 더한다. (2) 수 시간짜리 model-free 파일에서는 super-linear인 interaction이 prosody의 Python 구간과 GIL을 나눠 child 쪽이 빠를 수 있다. 2/20/60/180분 wall을 재어 교차점이 있으면 길이 상한을 둔다. (3) peak RAM은 부모만 재면 float64 사본(60분 16 kHz에서 약 460 MB)만큼 늘고, child를 포함한 true peak(R34의 방식)로는 준다. 측정 기준을 명시한다. 테스트는 tests/test_child_stage.py에 조건별 child 미기동과 출력 동일을 추가한다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 가능. 독립 추정: stt none이면 child 시작(STT stage 시작)부터 prosody 자리까지 겹칠 일이 없다: Stt는 즉시 반환하고(stt.py:512-516) align은 빈 stt_segments라 즉시 끝난다(align.py:64). laptop profile의 align 4.46 s는 합성 단어를 넣은 STT stage로 잰 값이라 여기에 해당하지 않는다. 따라서 절감은 child 기동 1.0-1.75 s(R34: import 1.75 s)와 pipe 전송(4·sr·T 바이트: 2분은 7.7 MB로 무시, 60분 16 kHz는 230 MB로 약 0.2-0.5 s 추정)의 합으로, 60 s 이상 model-free 실행당 약 1.0-2.2 s이다. quick suite 6개 항목에는 0이다. in-process 경로는 new12 이전의 경로이자 지금의 60 s 미만 경로이고 child 실패 때의 fallback(runner.py:171-173)이므로 출력은 구조상 같다. 손실은 조건을 `stt.backend != "none"` 하나로 둘 때 생긴다: stt none에 AST(GPU)를 켠 구성에서는 prosody가 다시 tail의 GIL을 잡는다(R34: child 도입으로 audio_events 6.19 -> 4.89 s, prosody 3.78 -> 1.87 s). 그 이득이 기동비보다 크므로 `audio_events.backend`와 `laughter_backend`가 모두 none일 때만 child를 끄도록 조건을 좁힌다. 긴 model-free 파일에서는 beside thread의 prosody가 interaction과 GIL을 나누므로 2/20/60/100분 wall을 조건 유무로 재고, 교차점이 있으면 길이 상한을 둔다. 메모리는 측정 기준에 따라 부호가 바뀐다: R34의 true peak(child 포함)로는 child의 108 MB와 오디오 사본만큼 줄지만 부모 프로세스만 재면 float64 사본(8·sr·T, 60분 16 kHz에서 약 460 MB)만큼 늘어 +10 %를 넘을 수 있으므로 tree peak를 기준으로 명시한다. 테스트는 tests/test_child_stage.py에 조건별 child 미기동과 조건 전후 출력 동일을 추가한다.

#### LME-05 · _fastload의 pinned 버퍼를 16 MiB에서 4 MiB로 줄여 상주 pinned RAM을 128 MB에서 32 MB로 낮춘다
- **등급**: 영향 A · 정확성 E0 · 공수 XS · 우선순위 P0 · 분류 memory-ram · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/_fastload.py:40-42,270-280,304-305`
- **현재 동작**: `CHUNK_BYTES = 16 << 20`인 버퍼를 로딩 스레드마다 2개씩 잡는다. transformers의 4스레드에서 128 MB가 page-lock된 채 torch의 host 캐시에 남는다. R16은 mix_de의 peak RAM +127 MB(+2.7 %)를 이 버퍼 탓으로 적었다. R17(opt-fl2)은 4 MB와 64 MB를 속도 수단으로만 재고 'Chunk size: noise'로 닫았다(다섯 로드 합 7.13 s 대 7.25 s).
- **제안**: `CHUNK_BYTES`를 4 MiB로 바꾼다(32 MB pinned). 중간값 8 MiB(64 MB)도 같은 A/B에 넣는다. 다른 코드는 그대로다.
- **기대 효과**: pinned 8개 x 16 MiB = 128 MB가 8 x 4 MiB = 32 MB가 되어 CUDA load가 있는 항목의 peak RAM이 최대 96 MB 준다(회의와 mix_de의 약 1.8 %, FLEURS 항목의 3.6-4.2 %). 속도는 opt-fl2에서 round 2 합 7.13 대 7.25 s, 두 round 합 14.47 대 14.38 s로 부호가 엇갈려 잡음이다. (분석가 원추정: CUDA 로드를 하는 모든 항목에서 peak RAM -96 MB(8 MiB이면 -64 MB)이다. opt-fl2 기준 로드 시간 차이는 다섯 로드 합 +0.12 s로 잡음 범위다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 같은 바이트가 같은 순서로 같은 텐서에 복사된다. 조각 크기만 다르고 tests/test_fastload.py가 비트 동일성을 이미 검사한다.
- **잃을 수 있는 것**: 속도: opt-fl2에서 aligner 1.31 -> 1.44 s, Whisper 1.19 -> 1.25 s로 명목상 느린 로드가 있었다. '어느 항목도 느려지지 않는다'는 규칙을 쌍별 A/B로 통과해야 한다. 통과하지 못하면 8 MiB를 택하거나 기각한다.
- **검증 방법**: quick suite A/B에서 각 항목의 wall과 peak RAM을 보고 opt-fl2 방식의 로드별 시간을 3회 반복한다. tests/test_fastload.py를 4 MiB에서 통과시킨다.
- **선행 기록**: R17(조각 크기 4/64 MB: 속도 수단으로 기각). 새 각도는 메모리다. R16(pinned 128 MB의 출처) (검증: 기각 이력 있으나 새 각도)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. `CHUNK_BYTES = 16 << 20`(:42)과 thread당 버퍼 2개(:276)는 맞고, R16의 mix_de +127 MB 귀속과 R17의 4 MB 수치도 registry와 일치한다. 출력 손실은 구조상 없다: 같은 바이트가 같은 offset에 들어가고 조각 경계만 바뀌며, tests/test_fastload.py:159가 CHUNK_BYTES를 1000으로 바꿔 다조각 경로를 이미 비트 단위로 검사한다. 남는 위험은 속도뿐이다: 조각 수가 4배(16 GB 기준 약 1,000개에서 4,000개)라 readinto와 비동기 copy 호출이 늘고 aligner 1.31에서 1.44 s라는 명목상 열세가 있었으므로 항목별 쌍 A/B를 3회 이상 돌려 통과시켜야 하며, 못 하면 8 MiB를 쓴다. 96 MB는 상한이다: R16에서 회의는 +8 MB만 보였으므로 torch의 pinned cache가 실제로 얼마를 쥐는지 peak RAM으로 직접 재야 한다.
- **2차 의견(손실 사냥·레드팀)**: 성립 · 가드 조건부 허용 · 손실 없을 것으로 예상(테스트 필요). 독립 추정: pinned 총량은 loading thread 4개 x 버퍼 2개 x CHUNK_BYTES이므로 8 x 16 MiB = 128 MiB가 8 x 4 MiB = 32 MiB로 되어 최대 96 MiB(8 MiB이면 64 MiB)가 준다. quick 항목의 peak RAM 대비 96/5289 = 1.8 %(회의)에서 96/2263 = 4.2 %(fleurs_ko)이다. R16의 실측 귀속이 mix_de +127 MB, 회의 +8 MB였으므로 실현 폭은 0-96 MB로 본다. 속도는 R17(opt-fl2)의 다섯 load 합에서 round 2가 7.25 - 7.13 = +0.12 s, round 1이 (14.38 - 7.25) - (14.47 - 7.13) = 7.13 - 7.34 = -0.21 s로 부호가 갈리므로 0으로 본다. 출력 손실은 구조상 없다: 같은 바이트가 같은 offset에 들어가고 조각 경계만 바뀌며(_fastload.py:304-320), tests/test_fastload.py:159가 CHUNK_BYTES를 1000으로 바꿔 다조각 경로를 이미 검사한다. 가장 강한 반론은 속도 중립을 증명할 수 없다는 점이다: 예상 차이가 +-0.1 s로 quick A/B의 잡음보다 작고 R17에서 aligner 1.31 -> 1.44 s, Whisper 1.19 -> 1.25 s의 명목상 열세가 있었으므로, fresh process에서 load만 번갈아 10회 이상 재는 전용 측정으로 '느리지 않음'을 보여야 하고 못 보이면 8 MiB를 택하거나 기각한다. fresh CLI에서는 첫 load가 pinned 할당(128 MiB 대 32 MiB)을 치르므로 round 1 쪽 수치가 더 가깝다는 점도 같이 본다. 128 MiB라는 전제(버퍼 8개)는 thread-local(_fastload.py:270-280)과 torch의 pinned cache 재사용에 기대는데, transformers가 load마다 thread를 새로 만드는지와 그때 cache가 같은 크기 block을 재사용하는지는 라이브러리 내부라 확인하지 못했다: MSI에서 load 뒤의 working set을 직접 재어 확인한다. 채택된 최적화와의 충돌은 없고 peak CUDA는 변하지 않는다(진행 중인 copy는 버퍼 크기로 묶인다).

#### LDI-02 · laya agent(`_AGENTS`)가 프로세스 끝까지 해제되지 않아 둘째 분석의 STT 동안 GPU에 남는다
- **등급**: 영향 A · 정확성 E1 · 공수 S · 우선순위 P0 · 분류 memory-vram · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/text/sentiment.py:49-52,211-233; src/audioanalizer/pipeline/stages/stt.py:519,854-867; src/audioanalizer/pipeline/stages/audio_events.py:113-117; src/audioanalizer/pipeline/stages/text_metrics.py:349,470-477; src/audioanalizer/pipeline/runner.py:62-85`
- **현재 동작**: `_AGENTS: dict[str, Any] = {}  # model id -> loaded laya agent (one load per process)`(sentiment.py:49)에 `laya.load(model_id)`(:226) 결과가 들어가고, src 전체에서 이를 빼는 코드는 grep(pop/clear/del/def release)으로 찾지 못했다. registry에 따르면 laya는 CPU에서 `load_state_dict` 뒤 `.to(cuda)`로 올라간다 [R146]. 한 프로세스가 두 번째 파일을 분석하면 sentiment 모델이 다음 파일의 STT 구간(peak CUDA 4.8 GB, headroom 90-171 MB [R107]) 내내 카드에 남는다. 지금의 CLI는 파일당 프로세스 하나라서 드러나지 않는 잠복 문제이다.
- **제안**: `sentiment.release_idle()`을 추가해 `_AGENTS`와 `_PRELOADS`를 비우고 `gc.collect()` 뒤 `torch.cuda.empty_cache()`를 호출하며, `Stt.__call__`의 `self._release_idle()`(stt.py:519) 바로 옆에서 부른다. 단일 실행에서는 dict가 비어 있어 비용이 0이다. AST와 accent ECAPA(`_accent_cache`, text_metrics.py:349)도 같은 지점에서 같은 방식으로 다룬다(AST의 보유 여부는 확인 필요).
- **기대 효과**: 측정된 항목(quick suite 6개, 파일당 프로세스 하나인 CLI)에서는 이득이 0이다. 한 프로세스가 둘째 파일을 분석할 때만 STT 구간의 CUDA 상주분이 줄어드는데, laya는 디스크에서 F16 0.60 GiB이고(registry 2절) encoder를 float32로 만든다고 적혀 있어(R19) GPU 상주는 0.6-1.2 GiB 사이로 추정되며 측정된 적이 없다. 같은 방식으로 남는 AST(fp16, load peak 172-186 MB, R18)와 accent ECAPA까지 합치면 headroom 90-171 MB(R107)를 확실히 넘는다. (분석가 원추정: 다중 실행 프로세스에서 둘째 파일 이후의 peak CUDA가 laya 상주분만큼 내려간다. laya-multilingual은 647 MB download [R5]이므로 수백 MB 규모로 추정하며 측정 필요(`torch.cuda.memory_allocated`를 laya load 전후로 읽는다). 단일 실행에는 변화가 없다.; 근거 유형: 측정 필요)
- **무손실 근거**: 해제된 모델은 text_metrics에서 같은 `_agent()` 경로로 다시 load되므로 새 프로세스가 하는 것과 같은 연산이다. 단일 실행의 연산 순서는 바뀌지 않는다.
- **잃을 수 있는 것**: 다중 실행에서 파일마다 laya load 2.6 s를 다시 치른다(새 프로세스와 같으므로 지금보다 느려지지는 않는다). `_LOAD_ERRORS`는 유지해 실패한 load를 재시도하지 않게 해야 한다.
- **검증 방법**: 가짜 agent로 run 2회 뒤 `_AGENTS`가 STT 시작 시 비어 있음을 검사하는 단위 테스트를 둔다. MSI에서 2파일 batch의 둘째 파일 peak CUDA를 fresh 실행과 비교한다.
- **선행 기록**: R146, R107(headroom); 해제 자체는 registry에 없음 (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 불명 · 손실 가능 · 판정 가드 조건부 유지. 사실 주장은 코드와 맞다: `_AGENTS`를 비우는 코드는 src에 없고, AST도 `AudioEventsStage._tagger`(audio_events.py:114)에, accent 모델도 `TextMetrics._accent_cache`에 남으며 두 파일 모두 해제 코드가 없다(DiCoW만 speaker_stt.py:432-436에서 해제한다). 다만 제안한 위치(stt.py:519)에는 손실 시나리오가 셋 있다. (1) runner는 STT stage 직전에 `gc.collect(); gc.freeze()`를 하므로(`_FREEZE_BEFORE = "stt"`, runner.py:62-85의 주석 기준이며 호출 지점은 직접 읽지 못했다) 앞 파일의 agent는 이미 frozen 상태이고, agent에 순환 참조가 있으면 `Stt.__call__` 안의 `gc.collect()`가 회수하지 못해 CUDA가 비지 않는다: 해제는 freeze 앞(run 시작, 또는 `_freeze_gc` 직전에 참조만 끊어 그 collect를 재사용)에 두어야 한다. (2) 앞 run이 일찍 끝나 `laya-preload` thread가 살아 있으면 dict를 비운 뒤에 thread가 `_AGENTS`를 다시 채우므로 `_LOADING`을 잡고(또는 `settle()` 뒤에) 비워야 한다. (3) CPU-only나 VRAM이 넉넉한 카드의 다중 실행에서는 지금 유지되는 모델을 파일마다 다시 load하게 되어 순손실이므로 agent가 CUDA에 있을 때만 해제하고, 비운 것이 없으면 `gc.collect`와 `empty_cache`를 건너뛰어야 한다(1회 약 0.15 s, R42). 동치 테스트는 순환 참조를 가진 가짜 agent를 gc freeze를 켠 채 2회 run하여 STT 시작 시 weakref가 죽었는지, 해제 전후 `predict_batch` 결과가 bit 단위로 같은지, `_LOAD_ERRORS`가 유지되고 preload가 다시 시작되는지를 검사한다. 가장 강한 반론은 이것이 독립된 최적화가 아니라 LDI-01(batch 경로)의 필수 guard라는 점이며, 먼저 MSI에서 laya load 전후의 `torch.cuda.memory_allocated`와 2파일 in-process run의 둘째 파일 peak CUDA를 재야 한다. (relay된 사용자 질문 "얼마나 걸림?"에 대해: 이 검증 단계는 tool 호출 3회로 끝났고, workflow 전체의 소요 시간은 이 agent가 알 수 없다.)
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 가능. 독립 추정: 측정된 항목(파일당 프로세스 하나)에서는 0이다: `_AGENTS`가 비어 있어 동작이 같다. 다중 실행에서만 둘째 파일의 STT 구간 상주 CUDA가 줄어든다: laya는 CPU에서 `load_state_dict` 뒤 `.to(cuda)`로 올라가고(R146) download가 647 MB(R5)이므로 fp16이면 약 0.6 GB, encoder가 float32(R19)이면 최대 약 1.2 GB이며 실측은 없다. AST(`_tagger`, load peak 172-186 MB: R18)와 accent ECAPA(`_accent_cache`)도 남으므로 합계는 headroom 90-171 MB를 확실히 넘는다. 반대로 해제하면 파일마다 laya load 2.58 s(tokenizer 1.62 s가 laya의 process 캐시로 줄어드는지는 확인 불가)와 AST load를 다시 치른다. 제안한 위치는 틀렸다: runner가 `_freeze_gc()`(runner.py:281-282)를 한 뒤에 `Stt.__call__`(:301, stt.py:519)을 부르므로 앞 run의 agent는 이미 frozen이고, 순환 참조가 있으면 `gc.collect()`가 회수하지 못해 CUDA가 비지 않는다. 해제는 freeze 앞(run 시작 또는 `_freeze_gc` 직전)에 두어야 하며, 같은 이유로 기존 `_release_idle()`도 앞 run이 남긴 Whisper에는 듣지 않을 수 있다. AST와 accent가 남는 것은 코드로 확인했다(audio_events.py:114,167-172; text_metrics.py:349,470-477; 두 파일에 `empty_cache`가 없다): 같이 풀지 않으면 headroom을 넘는다. laya가 내부에 모델을 따로 쥐고 있으면 dict를 비워도 VRAM이 풀리지 않는데 이는 라이브러리 내부라 확인하지 못했다: MSI에서 해제 전후의 `torch.cuda.memory_allocated()`로 확인한다. 속도 손실도 있다: 지금 한 프로세스에서 `run()`을 여러 번 부르는 경로(테스트, 내장 호스트, CPU-only)는 모델을 유지하는데 해제하면 파일마다 다시 load하므로, agent가 CUDA에 있을 때만 풀고 푼 것이 없으면 `gc.collect`와 `empty_cache`를 건너뛴다. preload thread와의 경합은 text_metrics가 `finally`에서 `settle()`을 하므로(text_metrics.py:361-364) 좁지만 `_LOADING`을 잡고 비운다. 이것은 독립된 최적화가 아니라 LDI-01의 필수 guard이다. (relay된 사용자 질문 "얼마나 걸림?"에 대해: 이 검증 단계는 tool 호출 3회로 끝났고, workflow 전체의 소요 시간은 이 agent가 알 수 없다.)

#### LDI-03 · front의 import 구간 동안 cyclic GC를 멈춘다: 약 60만 객체가 쌓이는 동안 반복되는 full collection을 없앤다
- **등급**: 영향 A · 정확성 E0 · 공수 S · 우선순위 P0 · 분류 import-startup · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/runner.py:62-85,256-259,281-282,311-315; src/audioanalizer/cli.py:30-38; src/audioanalizer/pipeline/stages/diarization.py:114-121; src/audioanalizer/pipeline/stages/stt.py:496-501`
- **현재 동작**: `gc.freeze()`는 STT stage 직전에 한 번만 걸린다(`_FREEZE_BEFORE = "stt"`). 그 전까지 3,527개 모듈 import가 추적 객체를 약 60만 개까지 늘리는 동안 collector는 기본 threshold로 돌며, 살아 있는 모듈 객체 전체를 full collection마다 다시 훑는다. registry는 freeze 뒤에도 실행 전체에서 gen2 0.72-0.88 s, gen0+gen1 약 0.4 s가 남고 그중 STT 시작 이후는 0.29 s라고 기록한다 [R42, open lead 18]. 따라서 약 0.8-1.0 s가 GIL-bound인 front(와 tail)에서 쓰인다.
- **제안**: 깊이 카운터가 있는 작은 helper(`_gcpause.pause()`: 진입 시 `gc.disable()`, 마지막 탈출 시 원래 enabled였을 때만 `gc.enable()`)를 만든다. 적용 구간은 (a) cli.py 모듈 첫 줄부터 `runner.run`의 `_resolve_device` 끝까지, (b) `Diarization.prefetch`의 `work()` 전체(pyannote chain import와 load, FRONT_LOADS 해제와 같은 finally), (c) `Stt.prefetch`의 `work()`(`M.import_whisper()`)이다. 구간 길이는 import 시간(수 초)으로 한정되고 T에 비례하지 않는다. 기존 STT 직전 `gc.collect(); gc.freeze()`가 그동안 쌓인 것을 한 번에 처리한다. `AUDIOANALIZER_GC_PAUSE=0`으로 끈다.
- **기대 효과**: R42의 수치로 STT 이전 collector 시간은 (gen2 0.72-0.88 + gen0/1 0.37-0.45) - 0.29 = 약 0.8-1.0 s이다. freeze 직전의 full collection 1회(약 0.1 s)와 pause 해제 뒤 거대한 young generation을 훑는 1-2회(0.1-0.2 s)가 남으므로 순 절감은 0.3-0.6 s로 본다(차감으로 얻은 값이며 구간별 실측은 없다). (분석가 원추정: front의 gen2 약 0.45-0.7 s 중 대부분이 full collection 1회(약 0.06-0.1 s)로 줄어 quick meeting에서 0.3-0.6 s로 추정한다. 측정 필요(opt-gc-n18c처럼 gc.callbacks로 세대별 시간을 STT 전후로 나눠 잰다).; 근거 유형: 로그에서 유도)
- **무손실 근거**: collector가 도는 시점만 바뀐다. 참조 계수에 의한 해제와 모든 연산, 입력, 순서는 같다. 출력이 GC 시점에 의존하는 코드는 없다.
- **잃을 수 있는 것**: 정지 구간 동안 순환 참조 쓰레기(VAD, LID가 만든 것)가 수 초 더 남아 front의 RAM/CUDA가 조금 오를 수 있다. front의 peak는 STT의 peak보다 훨씬 낮고 STT 직전 collect가 치운다. `gc.disable`은 process-wide이므로 `run()`을 내장한 호스트 프로그램에도 영향을 주며, 예외 경로에서 반드시 복원해야 한다.
- **검증 방법**: tests/test_gc_freeze.py에 정상 종료, stage 실패, thread 안 예외 뒤 `gc.isenabled()`와 threshold가 원래대로인지 검사를 추가한다. quick A/B에서 출력 diff 0, peak RAM/CUDA, front 도달 시간(plain timer)을 비교한다.
- **선행 기록**: R42(STT 직전 freeze, 채택), open lead 18; import 구간의 GC 정지는 registry에 없음 (검증: 일부 선행)
- **검증 판정**: 사실 부분 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. freeze가 STT 직전 한 번뿐인 것과 약 60만 객체는 runner.py:62-75로 확인했다. 다만 0.8-1.0 s는 전체에서 STT 이후분을 뺀 추정이고, 3,527은 run 전체의 import 수이다. 'cli.py 첫 줄부터'는 그대로 쓰면 안 된다: 모듈 import 시점의 `gc.disable()`은 `--help`나 테스트의 import만으로 프로세스 GC를 꺼 둔다. 무거운 import는 `analyze()` 안(:31-33)과 `_resolve_device`에 있으므로 entry 함수 안에서 try/finally로 감싼다. 손실 후보는 메모리이다. pause (b), (c) 동안 메인 thread가 VAD, audio_quality, LID(GPU)를 돌리므로 순환 참조에 묶인 배열과 CUDA tensor(예: lightning의 `inspect.stack` frame이 잡는 checkpoint)가 load 끝까지 남고, 늦게 풀린 CUDA block이 allocator에 reserved로 남아 6 GB 카드의 headroom 90-171 MB를 줄일 수 있다. guard: lock이 있는 깊이 카운터, 진입 때 꺼져 있었으면 켜지 않음, 마지막 탈출에서 `gc.collect()` 1회, env 스위치, 예외와 thread 실패 뒤 `gc.isenabled()` 테스트. A/B에서 출력 diff 0, peak RAM, peak CUDA, STT 도달 시각을 quick 6개와 100분 파일로 확인한다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 없을 것으로 예상(테스트 필요). 독립 추정: R42: freeze가 있는 상태에서 run 전체 gen2 0.72-0.88 s(19회), gen0+gen1 0.37-0.45 s, STT 시작 이후 0.29 s이므로 STT 이전은 (0.72 + 0.37) - 0.29 = 0.80 s에서 (0.88 + 0.45) - 0.29 = 1.04 s이다. 약 60만 객체의 full pass 1회를 약 0.14 s(freeze 이전의 STT 이후 1.40 s를 약 10회로 나눈 추정)로 보면, pause를 freeze의 collect까지 유지할 때 1 pass만 남아 GIL 시간 0.66-0.90 s가 준다. 제안대로 import 끝에서 풀면 승격되지 않은 young generation 전체를 gen0, gen1, gen2에서 다시 훑는 3 pass(약 0.4 s)가 더 남아 0.25-0.5 s에 그친다. wall로는 0.3-0.7 s(회의 75 s의 0.4-0.9 %)로 보며, pass당 비용은 추정이고 구간별 실측은 없다. 가장 강한 반론은 pause를 푸는 시점이다: `gc.disable()` 동안 만든 객체는 하나도 승격되지 않으므로, 풀자마자 첫 gen0 collection이 약 60만 객체를 통째로 훑고 gen1과 gen2가 이를 반복한다. 그것도 pyannote run이 시작되는 임계 구간에서 임의의 thread가 GIL을 쥔 채로 한다. 따라서 탈출 시점을 `_freeze_gc` 안(collect, freeze, 그 다음 enable)으로 옮겨야 이득이 온전하고, AUDIOANALIZER_GC_FREEZE=0일 때는 마지막 탈출에서 collect를 한 번 해야 한다. (b)와 (c)는 thread 안에서 걸어도 process-wide라서 사실상 front 전체(VAD, LID, pyannote run)가 GC 없이 돈다: 순환 참조에 묶인 CUDA tensor와 checkpoint(lightning의 `inspect.stack` frame)가 freeze의 collect까지 남고 그 collect 뒤에는 `empty_cache`가 없어 reserved가 headroom 90-171 MB를 줄일 수 있으므로 peak CUDA(reserved)와 peak RAM을 quick 6개와 100분 파일에서 잰다. pyannote load thread가 끝나지 않는 경우(`_FRONT_WAIT_SEC`가 다루는 상황)에는 pause가 run 내내 남아 긴 파일에서 쓰레기가 무한히 쌓이므로, runner가 freeze 지점과 `finally`에서 pause를 무조건 끝내야 한다. cli.py 모듈 첫 줄의 disable은 `--help`, 테스트의 import, `run()`을 내장한 호스트의 GC까지 끄므로 불가하고 `analyze()`와 `run()` 안에서 try/finally로 건다. 출력은 collector 시점에 의존하지 않으므로 E0이며, Python 3.11-3.13은 같은 세대형 collector라 동작이 같다.

#### LDI-06 · CLI 종료의 interpreter teardown을 줄인다: 출력 기록 뒤 `gc.disable(); gc.freeze()`, console script에서는 flush 뒤 `os._exit`
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 import-startup · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/cli.py:52-68,124-125; src/audioanalizer/pipeline/runner.py:311-315; pyproject.toml:75-76`
- **현재 동작**: run 끝에서 `gc.unfreeze()`(runner.py:315)가 frozen 객체 전부를 gen2로 되돌린 뒤 `analyze`가 JSON을 쓰고 반환한다. 그 뒤 CPython 종료 절차가 약 60만-100만 추적 객체에 대해 full collection을 2회 이상 돌리고, 3,500여 모듈을 하나씩 해제하며, torch와 CUDA context를 정리한다. registry는 CLI 프로세스의 시작/종료 1.3 s가 driver wall 밖에 있고 조사되지 않았다고 적는다 [R11].
- **제안**: 1단계: `analyze`가 출력을 쓴 직후 `gc.disable(); gc.freeze()`를 호출해 종료 시 collection이 영구 세대를 훑지 않게 한다. 2단계: pyproject의 script를 `audioanalizer.cli:main`으로 바꾸고, `main()`이 `app()`의 SystemExit를 잡아 종료 코드가 0이고 analyze가 성공 표시를 남겼을 때만 `sys.stdout.flush(); sys.stderr.flush(); os._exit(0)`를 호출한다. 그 밖의 경우(오류, 다른 명령, 테스트의 in-process 호출)는 지금과 같은 정상 종료이다.
- **기대 효과**: registry의 1.3 s는 시작과 종료의 합이고 분할은 측정된 적이 없다. 시작 몫을 빼면 종료는 1 s 미만이 상한이며, 1단계(freeze)는 종료 시 full collection 2회분인 0.1-0.4 s, 2단계(os._exit)까지 합쳐 0.3-0.9 s로 추정되나 확인 불가이다. (분석가 원추정: 종료 구간의 대부분으로 추정하나 1.3 s의 시작/종료 분할이 알려져 있지 않다. 1단계 0.1-0.4 s, 2단계 합계 0.3-1.0 s 추정, 측정 필요("wrote" 출력 시각과 프로세스 종료 시각의 차).; 근거 유형: 측정 필요)
- **무손실 근거**: JSON은 `write_text`가 파일을 닫은 뒤이므로 이미 OS에 넘어가 있다. 이후 단계는 출력을 만들지 않는다.
- **잃을 수 있는 것**: `os._exit`는 atexit handler와 `__del__`을 건너뛴다. src에는 atexit 사용이 없고(grep) ingest의 임시 폴더는 context manager(ingest.py:51)로 이미 지워지지만, 서드파티 handler(logging flush, coverage)가 생략된다. stdout으로 JSON을 내는 경로는 flush를 명시해야 한다. 1단계만으로는 이 위험이 없다.
- **검증 방법**: subprocess로 CLI를 실행해 종료 코드, stdout 바이트, 출력 파일이 전후 동일한지 검사하고, 임시 폴더가 남지 않는지 확인한다. MSI에서 fresh CLI의 프로세스 수명(외부 Measure-Command)을 3회씩 비교한다.
- **선행 기록**: R11(시작/종료 1.3 s: open), R42 (검증: 일부 선행)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 가능 · 판정 가드 조건부 유지. `gc.unfreeze()`(runner.py:315), script 진입점 `audioanalizer.cli:app`(pyproject.toml:76), src에 atexit가 없고 임시 폴더가 ingest.py:51의 context manager뿐이라는 것은 확인했다. 제안 그대로는 손실이 있다: 1단계를 `analyze` 함수 안에 두면 tests/test_cli.py의 CliRunner 호출 뒤 pytest 프로세스의 GC가 꺼지고 freeze된 채 남아 tests/test_gc_freeze.py:93,102,119의 `get_freeze_count() == 0`이 깨지며, `analyze`를 in-process로 부르는 모든 호출자가 같은 일을 겪는다. 두 단계 모두 프로세스가 끝나는 것이 확실한 `main()`에만 두어야 한다. os._exit는 서드파티의 atexit와 `weakref.finalize`(임시 폴더 정리, joblib, logging flush)를 건너뛰므로 실제 모델로 CLI를 돈 뒤 %TEMP%에 새 항목이 남지 않는지 MSI에서 확인하고, main 외 non-daemon thread가 살아 있으면 정상 종료로 떨어지게 하며, 끄는 환경 변수를 둔다. 먼저 'wrote' 출력 시각과 프로세스 종료 시각의 차를 재서 0.2 s 미만이면 버린다.

#### LDI-08 · `import torch`(`_resolve_device`)를 thread로 돌리고 그동안 메인 thread가 ingest를 수행한다
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 concurrency · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/runner.py:37-49,256-259,290-293; src/audioanalizer/pipeline/stages/ingest.py:36-107`
- **현재 동작**: `ctx.device = _resolve_device(cfg)`(runner.py:258)가 device auto일 때 메인 thread에서 torch를 import하고(2.1-2.2 s, "mostly DLL loading with the GIL let go" [r17c#25]) 그 뒤에 ingest가 돈다(front timeline: import torch 1.7-3.9, ingest 3.9-4.1 [r17c#12]). ingest는 `ctx.device`를 읽지 않는다(ingest.py grep). device는 ingest 뒤의 `_start_prefetches`에서 처음 쓰인다.
- **제안**: `run()`에서 `_resolve_device(cfg)`를 thread로 시작하고(결과와 예외를 보관), ingest stage를 실행한 뒤 `_start_prefetches` 직전에 join해 `ctx.device`를 넣는다. ingest가 예외를 내면 finally에서 thread를 join한 뒤 전파한다. 사용자 지정 stage 목록에서 첫 stage가 ingest가 아니면 그 stage 전에 join한다.
- **기대 효과**: quick meeting의 ingest는 3.9-4.1 s 구간의 약 0.2 s이므로 prefetch 시작이 최대 0.2 s 앞당겨진다(wall의 약 0.3 %로 A/B 잡음 아래). 긴 mp3나 Media Foundation 변환을 거치는 입력에서는 decode 시간만큼, 상한은 torch import 길이인 약 2.1 s이다. (분석가 원추정: ingest 시간만큼이다. quick meeting에서 최대 0.2 s이고, 긴 파일이나 Media Foundation 변환을 거치는 컨테이너에서는 decode 시간(최대 약 2 s = torch import 길이)까지이다. 측정 필요.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 두 작업은 서로의 결과를 읽지 않으며 각각 같은 연산을 한다. device 값과 ingest 결과는 그대로이다.
- **잃을 수 있는 것**: torch를 메인이 아닌 thread에서 import한다(R9에서 출력이 같았음). ingest의 Python 부분이 GIL을 잡는 만큼 torch import가 늘어질 수 있다(R9: 2.2 → 3.75 s는 GIL-bound import와 겹쳤을 때). `processing_time_sec`의 기준 `t0` 위치를 지금처럼 ingest 직전에 유지해야 한다.
- **검증 방법**: model-free와 가짜 torch로 device 결정, 예외 전파 순서, ingest 실패 시 thread가 남지 않음을 검사한다. fresh CLI wall을 quick meeting과 mp4 입력에서 3회씩 비교한다.
- **선행 기록**: R9, R10(torch를 GIL-bound import 옆에서 warm: 기각). 여기서는 torch의 DLL load를 GIL을 놓는 native decode와 겹치므로 기각 사유가 그대로 적용되지 않는다 (검증: 기각 이력 있으나 새 각도)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. ingest.py에 `device` 참조가 없고 ingest.py와 media.py의 import가 모두 top-level임을 확인했다. ingest 중 Python import가 겹치지 않으므로 R6의 부분 초기화 모듈 위험은 해당하지 않고, R10의 v1torch(겹칠 일이 없던 torch thread)와는 다른 각도이다. guard는 넷이다. (1) `t0`를 그대로 두면 `processing_time_sec`에 torch join 대기(최대 약 2 s)가 들어가 수치가 커지므로 join 대기 시간을 빼서 의미를 유지한다. (2) 예외 우선순위를 지금과 같게 한다: device 쪽 예외(DLL load 실패 OSError 등)가 ingest의 MediaError보다 먼저 전파되어야 한다. (3) 지금은 torch가 깨진 설치에서 ingest가 돌지 않으므로 `--keep-mp3` 파일도 생기지 않는다는 오류 경로의 부작용 차이를 테스트로 정한다. (4) `cfg.device`가 auto가 아니면 thread를 만들지 않는다. 먼저 잴 것은 plain timer의 prefetch 시작 시각과 100분 mp3, mp4 입력의 fresh CLI wall이다. quick 6개 항목에서는 통계적으로 보이지 않을 크기이다.

#### LDI-10 · 한 run 안에서 같은 repo의 Whisper processor를 두 번 만들지 않는다 (detection load와 route load)
- **등급**: 영향 B · 정확성 E1 · 공수 S · 우선순위 P1 · 분류 model-lifecycle · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:1555-1569; src/audioanalizer/pipeline/stages/stt.py:839-867`
- **현재 동작**: `Whisper.load`는 호출마다 `WhisperProcessor.from_pretrained(repo, **kw)`(:1562)를 실행한다. 첫 route가 다른 모델인 파일에서는 Whisper large-v3가 detection용과 route용으로 두 번 load되며 [R117], processor(tokenizer JSON parse와 feature extractor 생성, GIL 보유)는 load당 0.24 s로 기록돼 있다(cProfile 수치, R26).
- **제안**: STT stage 범위의 dict `(class 이름, repo, str(cache_dir), offline) -> processor`를 두고 `Whisper.load`가 먼저 조회한다. STT stage가 끝날 때 dict를 비워 tail에서 메모리를 잡지 않게 한다. wrapper가 processor/tokenizer 상태를 바꾸지 않는다는 것을 테스트로 고정한다(바꾸는 호출이 있으면 이 안은 접는다).
- **기대 효과**: 0.24 s는 cProfile 수치(R26)라 plain으로는 0.1-0.15 s로 추정한다. route용 Whisper load 1.22 s 안의 일부이고 메인 thread 임계 경로이다. Whisper가 두 번 load되는 파일(quick meeting, ls_other 등)에서만 얻고, `_idle` 재사용으로 한 번만 load하는 es/de/it/ja 파일에서는 0이다. (분석가 원추정: Whisper가 두 번 load되는 파일에서 0.1-0.24 s이다(plain timer로는 0.24 s보다 작을 수 있음, 측정 필요). LDI-01의 batch에서는 파일마다 추가로 얻는다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 같은 파일에서 만든 같은 객체를 재사용한다. 객체가 불변으로 쓰이는 한 연산과 값이 같다.
- **잃을 수 있는 것**: tokenizer에 prefix token 같은 가변 상태가 있어 한 사용이 다음 사용에 새면 출력이 달라진다. processor가 Granite/Qwen3 route 동안 RAM에 남는다(수십 MB 추정, peak RAM 측정 필요).
- **검증 방법**: transcribe 전후 tokenizer 상태 dump가 같은지, 재사용 processor와 새 processor의 feature와 token id가 같은지 검사한다. quick meeting 출력 diff 0과 peak RAM을 확인한다.
- **선행 기록**: R26(processor 0.24 s: open), R117(Whisper 두 번 load), R115(route 순서 변경은 기각: 이 안은 순서를 바꾸지 않음) (검증: 일부 선행)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. `Whisper.load`가 호출마다 processor를 만들고(:1562) `Stt._release`가 모델과 함께 버리는 것(stt.py:859-867)을 확인했다. wrapper의 processor 사용은 `tokenizer.decode`, `tokenizer.encode`, `get_prompt_ids`, `feature_extractor(...)`, `eos_token_id` 읽기뿐이고 `set_prefix_tokens` 같은 상태 변경 호출은 grep에 없다. 다만 fast tokenizer는 호출마다 backend의 truncation/padding 상태를 다시 쓰므로 불변은 테스트로 고정해야 하고, 그래서 E0가 아니라 E1이다. guard: key에 repo, cache_dir, offline을 넣는다. dict는 STT stage 호출 범위로 두고 예외 경로에서도 finally로 비운다. 재사용 processor와 새 processor의 feature, prompt id, decode 결과가 bit 단위로 같은지 검사한다. Granite/Qwen3 차례 동안 processor가 남는 RAM(10-30 MB 추정, peak 5289 MB의 0.6 % 이하)을 A/B로 확인한다. 가장 강한 반론은 이득이 quick A/B 잡음(약 0.5 s) 아래라 plain timer로만 증명된다는 점이다.

#### LDI-11 · analyze_on_msi.ps1의 SSH 연결 7-8회를 3회로 줄이고 코드가 같으면 sync를 건너뛴다
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 dev-loop · 분석가 신뢰도 medium
- **위치**: `scripts/second_pc/analyze_on_msi.ps1:33-44,47,49-74,76-83,87-98,100-109`
- **현재 동작**: 실행마다 `Invoke-Msi` 3회(:47 mkdir, :59 해제와 pip 검사, :87 분석)와 scp 4회(:56 code.tgz, :77 입력, :81 config, :101 결과; `-KeepMp3`면 :107 추가)로 연결을 7-8번 새로 맺고, 원격 `powershell -EncodedCommand`를 3번 띄운다. `-NoSync`가 아니면 매번 src, scripts, configs, data, schema, tests, licenses 전체를 tar/gzip해 보내고 원격에서 전부 덮어쓴다(:52-63).
- **제안**: 올리기는 `sftp -b -` 한 연결로 `mkdir <run>`과 code.tgz, 입력, config의 `put`을 수행하고, 원격 작업은 `Invoke-Msi` 한 번(해제, pyproject 해시 검사, 분석)으로 합치며, 내려받기는 `sftp -b -` 한 연결로 result.json과 `-get audio.mp3`를 받는다. sync 생략: 보낼 트리의 (경로, 크기, mtime) 해시를 원격 `.sync.sha256`에 저장하고, laptop 쪽 기록이 같으면 tgz 없이 해시만 보내 원격이 자기 stamp와 대조한 뒤 다르면 특수 종료 코드로 전체 sync를 요구한다. sync 직후 원격에서 `python -m compileall -q src`를 돌려 첫 실행의 컴파일 시간이 측정에 섞이지 않게 한다.
- **기대 효과**: 제품 파이프라인의 wall(quick suite 307 s)에는 한 푼도 들어가지 않고 laptop에서 MSI로 분석을 보내는 dev-loop에만 해당한다. 연결 7회(-KeepMp3 8회)에서 3회로 줄면 handshake 4-5회와 원격 PowerShell 기동 2회가 빠져 실행당 1-5 s로 추정되나 Tailscale 경유 handshake 시간이 측정된 적이 없어 확인 불가이다. (분석가 원추정: 연결 4-5회와 원격 PowerShell 기동 2회, 변경 없을 때의 tar/전송/해제가 사라진다. 실행당 수 초로 추정하며 측정 필요(`Measure-Command { ssh msi exit }`와 각 단계 시각).; 근거 유형: 측정 필요)
- **무손실 근거**: 원격에서 실행되는 명령과 그 입력 파일은 같다. 전송 방식과 단계 묶음만 바뀐다.
- **잃을 수 있는 것**: sync 생략 판정이 틀리면 옛 코드로 분석하게 된다. 다른 경로(`_push_new.ps1` 등)가 원격 코드를 바꾸는 경우를 원격 stamp 대조로 막아야 하며, 그런 경로도 stamp를 지우게 해야 한다. sftp batch의 Windows 경로 표기와 실패 처리(`-` 접두)를 검증해야 한다.
- **검증 방법**: 같은 입력을 옛 script와 새 script로 돌려 result.json이 시간 필드 외에 같고, 원격 코드를 일부러 바꿨을 때 전체 sync로 돌아가는지 확인한다. 단계별 wall을 기록해 비교한다.
- **선행 기록**: 없음 (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 코드 사실은 모두 맞다: Invoke-Msi 3회(:47, :59, :87)와 scp 4회(:56, :77, :81, :101; -KeepMp3면 :107)이고 tar는 tests와 licenses까지 매번 보낸다(:52-54). risks의 예시는 부정확하다: `_push_new.ps1`은 `D:\aa-opt\new`에 풀며 `$RemoteDir`(D:\AudioAnalizer)를 건드리지 않는다. 유일한 실질 손실 경로는 sync 생략 판정이 틀려 옛 코드로 분석하는 것이므로, laptop 쪽 기록이나 원격 stamp 파일이 아니라 원격이 자기 실제 트리의 내용 해시를 계산해 대조하게 하고(mtime은 tar/OneDrive에서 흔들린다) 불일치나 판정 불가 시 항상 전체 sync로 떨어지게 해야 한다. 현행 tar 덮어쓰기는 laptop에서 지운 파일을 원격에 남기는데 이 문제는 그대로이므로 별도 항목으로 적어 둔다. 먼저 `Measure-Command { ssh msi exit }`로 연결당 비용을 재서 1 s 미만이면 우선순위를 낮춘다.

#### LDI-05 · cold cache에서 다음 모델의 safetensors 파일을 배경 thread가 순차 read-ahead한다 (front 동안 detection용 Whisper부터)
- **등급**: 영향 B · 정확성 E0 · 공수 M · 우선순위 P2 · 분류 io · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/_fastload.py:87-103,283-326; src/audioanalizer/pipeline/stages/stt_models.py:135-148; src/audioanalizer/pipeline/stages/stt.py:480-508`
- **현재 동작**: weight는 load 시점에 `_read`가 loading thread 4개에서 tensor 단위로 흩어진 offset을 `readinto`로 읽는다. warm에서는 4.5 GB/s이지만 OS page cache가 비어 있으면 thread 4개의 비순차 읽기가 되고 그 시간이 전부 메인 thread의 load 대기에 들어간다. registry에는 cold 수치가 구 경로의 Whisper 9.06 s(warm 3.42 s) 하나뿐이고 `_fastload`의 cold 수치는 없다. src에 read-ahead 코드는 없다(grep 확인). 한 회의 실행이 읽는 weight는 Whisper 3.09 + Granite 5.04 + Qwen3-ASR 4.08 + aligner 1.84 + DiCoW 1.62 GB 등 약 16 GB이다.
- **제안**: `_fastload.warm(paths)`를 추가한다. daemon thread 하나가 `os.open(path, O_RDONLY | O_BINARY | O_SEQUENTIAL)`로 열고 8 MiB bytearray에 `readinto`를 반복해 버린다(파일 I/O는 GIL을 놓는다). 호출 시점은 (1) `Stt.prefetch`에서 detection용 Whisper 파일, (2) 각 route의 load가 끝난 직후 다음 route의 파일이다. 경로는 `huggingface_hub.try_to_load_from_cache`로 offline 해석한다. 파일의 첫 64 MiB를 재서 이미 cache에 있는 속도이면 그 파일은 건너뛴다(판정 임계값은 측정으로 정한다).
- **기대 효과**: warm 실행은 0이다. cold 가산분의 근거인 9.06 대 3.42 s는 프로세스 첫 load 비용(R15: 첫 load가 둘째보다 약 3 s 김)이 섞인 값이라 디스크 몫이 아니다. NVMe 순차 2-3 GB/s와 page cache 4.5 GB/s의 차이로 보면 3 GB당 0.4-0.9 s, 16 GB 전체로 부팅 뒤 첫 실행 한 번에 2-4 s가 상한이며 `_fastload`의 cold 수치는 없어 확인 불가이다. (분석가 원추정: 부팅 뒤 첫 실행에서 모델당 cold 가산분(구 경로 기준 Whisper 5.6 s)이 앞 stage와 겹쳐 사라진다. 실행당 수 초에서 십수 초로 추정하며 측정 필요(standby list를 비운 뒤 quick meeting을 read-ahead 유무로 실행). warm 실행의 이득은 0이다.; 근거 유형: 측정 필요)
- **무손실 근거**: 같은 파일을 한 번 더 읽어 버릴 뿐이고 모델에 들어가는 바이트와 연산은 그대로이다.
- **잃을 수 있는 것**: warm 실행에서는 배경 core 하나가 최대 16 GB를 memcpy하므로 메모리 대역폭 경합으로 느려질 수 있다(R136의 관찰). 건너뛰기 판정이 빠른 NVMe의 cold 속도와 구분되지 않을 수 있다. MSI의 RAM이 weight 전체를 cache에 담지 못하면 먼저 읽은 파일을 밀어낼 수 있다. "warm에서 어떤 항목도 느려지지 않음"을 A/B로 보여야 한다.
- **검증 방법**: tests/test_fastload.py에 warm()이 파일을 수정하지 않고 load 결과가 bit 단위로 같음을 추가한다. MSI에서 cold 1회와 warm quick A/B(6개 항목 wall, peak RAM)를 측정한다.
- **선행 기록**: R24(mmap 기각: page fault 비용, readinto 유지), R17, R26(cold와 초회 비용은 측정만 됨). read-ahead는 registry에 없음 (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 가능 · 판정 가드 조건부 유지. src에 read-ahead 코드가 없다는 것과 `_read`가 loading thread에서 tensor offset별로 readinto한다는 것은 맞다. 출력은 구조상 같지만 속도 손실 경로가 둘 있다: (1) warm에서 건너뛰기 판정이 틀리면 배경 thread가 최대 16 GB를 memcpy해 메모리 대역폭을 나눠 쓴다(R136). (2) cold에서는 front의 critical path가 바로 디스크에서 읽는 import chain(.pyc와 DLL 수천 개)이라 3 GB 순차 읽기가 그것과 NVMe를 다툰다. MSI의 RAM 크기는 registry에 없어(확인 불가) weight 16 GB가 standby list에 다 들어가는지, 먼저 읽은 파일이나 모듈 cache를 밀어내는지 판단할 수 없다. 구현 전에 재부팅 직후 quick meeting의 load별 시간을 warm과 비교해 cold 가산분이 합 1 s 미만이면 버린다. 넘으면 cold와 warm 양쪽의 항목별 A/B와 64 MiB probe의 오판율을 통과 조건으로 둔다.

### 6.2.4 채택 후보 (영향 C: 미세 최적화 · 코드 건강)

#### LDI-16 · analyze_on_msi.ps1: 작은따옴표가 든 입력 파일 이름에서 원격 script가 깨지고, 진행 메시지가 캠페인 이전 수치이다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 correctness-bug · 분석가 신뢰도 high
- **위치**: `scripts/second_pc/analyze_on_msi.ps1:84,86,93 (같은 방식의 전개: 47,60-63)`
- **내용**: 원격 script 본문에 입력 경로가 `'$run\$name'`(:93)으로 작은따옴표 안에 그대로 전개된다. 파일 이름에 `'`가 있으면 원격 PowerShell 문자열이 중간에 끝나 parse 오류로 실패한다. :86의 안내 "models load in a few minutes; a 14-min video took 12 min"은 최적화 이전 수치이다. → 원격 본문에 넣는 모든 경로(`$run`, `$name`, `$cfgArg`, mp3 경로)를 `-replace "'", "''"`로 escape하는 helper를 거쳐 넣는다. :86의 문구에서 낡은 수치를 뺀다.
- **효과와 무손실 근거**: 속도 이득은 0이다. 작은따옴표가 든 파일 이름에서 원격 실행이 실패하던 것이 없어지는 정확성 수정이다. (정적 추정) / 정상 이름에서는 전개 결과가 같다.
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 구성상 없음 · 판정 유지. `'$run\$name'`(:93)과 `'$cfgArg'`, `--keep-mp3 '$run\audio.mp3'`(:84)가 작은따옴표 문자열 안에 그대로 전개되는 것이 맞고, EncodedCommand라서 문제는 PowerShell 따옴표 하나뿐이다. 제안의 `-replace "'", "''"`는 부족하다: PowerShell은 굽은 따옴표(U+2018, U+2019, U+201A, U+201B)도 작은따옴표 구분자로 읽으므로 `Don’t stop.mp4` 같은 이름이 여전히 깨진다. `[System.Management.Automation.Language.CodeGeneration]::EscapeSingleQuotedStringContent`를 쓰거나 다섯 문자를 모두 겹쳐야 한다. 따옴표가 없는 이름에서는 전개 결과가 문자 단위로 같아 손실이 없다. :86의 '14-min video took 12 min' 문구가 캠페인 이전 수치인 것도 맞다.

#### LDI-09 · ECAPA checkpoint load의 복사 3회를 1회로: `torch.load(mmap=True)` + `load_state_dict(assign=True)` 뒤 `.to(cuda)`
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 model-lifecycle · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/ecapa.py:1242-1256,1273-1288,1346-1374`
- **내용**: `_load_state`가 `torch.load(str(path), map_location="cpu", weights_only=True)`(:1246)로 checkpoint 전체를 새 pageable 메모리에 읽고, `module.load_state_dict(state, strict=True)`(:1254)가 방금 `_build`(:1356)가 초기화한 parameter에 다시 복사하며, `nn.ModuleDict(modules).to(self.device)`(:1285)가 카드로 한 번 더 복사한다. LID와 accent classifier 각각에 대해 실행되며 run 안의 load 시간은 0.29 s와 0.27 s이다 [R29]. → device가 CUDA일 때만 `torch.load(..., weights_only=True, mmap=True)`로 연다(legacy 형식이라 RuntimeError/ValueError가 나면 지금의 호출로 fallback). `load_state_dict(state, strict=True, assign=True)`로 parameter와 buffer가 file-mapped tensor 자체가 되게 하고 `state`를 지운다. 이어지는 `.to(device)`가 page cache에서 카드로 한 번만 복사하고 mapping은 해제된다. 모듈 생성과 초기화는 그대로 둔다(RNG 소비 동일).
- **효과와 무손실 근거**: R27의 실측(mmap된 CPU tensor를 GPU로 약 2.4 GB/s, `.to` 약 2.7 GB/s)으로 환산하면 약 84 MB짜리 embedding checkpoint 하나에서 빠지는 것은 read 25-40 ms와 memcpy 10-15 ms이고 page fault가 일부를 되돌려 classifier당 0.03-0.05 s, 합계 0.06-0.1 s이다. LID 쪽은 pyannote를 기다리는 구간 안이라 wall로는 0.02-0.05 s 정도만 남고 부호도 측정 전에는 확실하지 않다. (정적 추정) / 같은 바이트가 같은 dtype으로 parameter에 들어간다. strict=True 검사는 유지된다. 모든 parameter와 buffer의 sha256이 지금 경로와 같다는 것을 테스트로 증명한다.
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 가능 · 판정 가드 조건부 유지. 코드 경로(:1246 torch.load, :1254 load_state_dict, :1285 `.to`)는 맞다. 다만 0.29 s와 0.27 s는 `load_classifier` 전체(hparams의 순수 Python YAML parse, `_build`의 무작위 초기화 포함)의 시간이고, checkpoint 크기 80 MB는 이 단계에서 확인 불가이다. 손실 시나리오는 셋이다. (1) `assign=True`는 파일의 dtype을 그대로 쓰므로 buffer dtype이 모듈과 다르면 지금의 `copy_` 변환이 사라져 수치가 바뀐다. (2) mmap 경로는 zip record의 CRC 검사를 거치지 않을 수 있어 지금 EcapaLoadError로 잡히는 손상 파일이 조용히 load될 수 있다(확인 필요). (3) `.to(cuda)`가 실패하면 Windows에서 파일 mapping이 GC까지 남는다. guard는 CUDA 전용, key별 dtype과 shape 일치 확인 뒤에만 assign, legacy 형식과 TypeError fallback, 전 parameter/buffer sha256과 posterior의 bit 동등 테스트이다. R24는 map 방식이 read보다 느렸다고 기록하므로 load를 perf_counter로 먼저 재고, 이득이 없으면 mmap 없이 `assign=True`만 쓰는 안(memcpy 1회 절감)으로 줄이거나 접는다.

#### LDI-13 · prosody child가 stage 모듈 14개 전부를 import한다: `pipeline/__init__`과 `stages/__init__`의 eager import를 지연하고 child에서 import 뒤 `gc.freeze()`
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 import-startup · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/__init__.py:1-2; src/audioanalizer/pipeline/stages/__init__.py:3-34; src/audioanalizer/_child_stage.py:155,161-164`
- **내용**: child의 `main()`이 `from audioanalizer.pipeline.base import Context`(:161)를 실행하면 `pipeline/__init__.py:2`의 `from audioanalizer.pipeline.runner import run`이 runner → `stages/__init__.py:3-18`을 거쳐 stt.py, stt_models.py, speaker_stt, text_metrics와 text/*, media(miniaudio), diarization 등 14개 stage 모듈을 모두 import하고 `DEFAULT_STAGES` 인스턴스 13개를 만든다. prosody가 실제로 쓰는 것은 base, config, schema, dsp, voice_quality, prosody뿐이다. child는 import 뒤 Python 루프(voice quality의 pulse walk)를 돌면서 기본 GC로 모듈 객체 전체를 반복해 훑는다. → `pipeline/__init__.py`의 `run`과 `stages/__init__.py`의 `DEFAULT_STAGES`, `assemble`를 PEP 562 `__getattr__`로 지연한다(`from audioanalizer.pipeline import run`, `stages.DEFAULT_STAGES`는 그대로 동작). child의 `main()`은 unpickle과 stage 생성 뒤 `stage(ctx)` 직전에 `gc.collect(); gc.freeze()`를 호출한다.
- **효과와 무손실 근거**: child는 STT 옆의 다른 core에서 돌므로 quick meeting wall 절감은 0이다. stage 모듈의 top-level import는 numpy, scipy, pydantic 외에 miniaudio, ctypes(winmf), difflib, statistics와 자체 모듈(stt.py, stt_models.py, text/*)뿐이라 child CPU 0.05-0.2 s와 child RAM 약 10 MB 정도로 추정된다. child가 임계 경로인 model-free 실행에서만 그만큼 wall이 준다. (정적 추정) / import 시점과 collector 시점만 바뀐다. prosody stage 코드와 입력은 같다.
- **검증 판정**: 사실 부분 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. pipeline/__init__.py:2가 runner를, runner.py:33이 stages를 eager import하는 것과 stage 모듈 14개, 인스턴스 13개는 확인했다. 다만 연쇄 import를 처음 일으키는 곳은 :161이 아니라 :155의 `pickle.loads(head)`이다(`diar_segments`의 DiarSegment가 pipeline.base에 있다). child 안 GC 비용은 측정된 적이 없다. guard는 다음과 같다. `DEFAULT_STAGES`는 stage가 모델을 들고 있는 singleton이므로 지연 생성이 두 thread에서 두 번 일어나지 않게 별도 submodule의 import lock에 맡긴다. tests의 `from audioanalizer.pipeline.stages import DEFAULT_STAGES`, `from audioanalizer.pipeline import runner`, cli.py:33의 `from audioanalizer.pipeline import run`이 그대로 동작하는지 전체 suite로 확인한다. child에서 `sys.modules`에 stt_models가 없는지 검사하는 테스트를 추가한다. child의 `gc.collect(); gc.freeze()`는 출력에 영향이 없지만 이득은 재 봐야 한다. 가장 강한 반론은 wall 이득이 0인 변경에 공개 import 표면을 건드린다는 점이다.

#### LDI-14 · `_pkgmap.environment_key`: dist-info마다 `os.stat` 4회 대신 scandir 1회, metadata가 없는 sys.path 항목은 key에서 뺀다
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 caching · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/_pkgmap.py:40-69 (key 사용 117-124, _KEEP 28)`
- **내용**: dist-info/egg-info 폴더마다 `for leaf in ("RECORD", "installed-files.txt", "SOURCES.txt", "top_level.txt")`에 `os.stat`을 호출한다(:58-63). dist-info에는 installed-files.txt와 SOURCES.txt가 없으므로 distribution당 최소 2회가 OSError로 끝난다. 또 key에 `list(sys.path)` 전체(:42)가 들어가므로 script 폴더(`sys.path[0]`)가 다르면 cache 파일이 따로 생기고 그 폴더의 첫 실행이 stdlib 계산 2.7-3.5 s를 다시 치른다(open lead 25: 새 sys.path에서 약 +1 s 관측). → dist-info 폴더를 `os.scandir(e.path)`로 한 번 열어 네 이름의 `DirEntry.stat()`에서 mtime_ns와 size를 얻는다(Windows에서는 추가 호출 없음). key의 path 부분은 파일(zip)이거나 metadata 폴더를 하나 이상 가진 항목만 순서대로 넣는다. key 구성이 바뀌므로 `_FORMAT`을 올린다.
- **효과와 무손실 근거**: stat 절감은 transformers를 import하는 프로세스당 0.02-0.05 s 수준이다(distribution 수가 없어 확인 불가; 폴더당 stat 4회가 scandir 1회로). sys.path[0]이 다른 script의 첫 실행 2.7-3.5 s 재계산은 한 번씩 없어지지만 console script(`audioanalizer.exe`)는 sys.path가 고정이라 CLI 이득은 0이고 bench와 A/B arm 폴더에만 해당한다. (정적 추정) / mapping은 여전히 stdlib이 계산한 값이며 cache key만 바뀐다. metadata 폴더가 없는 path 항목은 `packages_distributions()`에 기여하지 않는다는 것을 stdlib 호출과의 `==` 테스트로 고정한다.
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. dist-info마다 os.stat 4회(:58-63)와 key에 `list(sys.path)` 전체(:42)가 들어가는 것은 맞다. `_KEEP = 8`이라 arm 폴더가 8개를 넘으면 cache 파일이 밀려나 재계산이 반복되는데, 이것이 open lead 25의 실제 크기이고 제안이 없애 준다. 손실 시나리오: 제안이 path 항목을 빼면 sys.path에 직접 올린 `.egg` 디렉터리(안의 `EGG-INFO`가 metadata)가 key에서 사라져 추가나 제거가 감지되지 않는다. 지금도 이름으로만 잡히는 경우이므로 이름이 `.egg`로 끝나거나 `EGG-INFO`를 가진 항목은 남겨야 한다. OSError로 읽지 못한 항목은 key에 남기고 metadata를 가진 항목들의 상대 순서를 유지한다. 테스트는 sys.path[0]만 다른 두 프로세스의 key 일치, dist-info 추가/삭제/RECORD 변경 시 key 변화, 왕복 결과의 stdlib `==`로 고정한다. DirEntry.stat()의 값은 os.stat과 다를 수 있으나 `_FORMAT`을 올리므로 일관성만 있으면 된다.

### 6.2.6 기각 · 중복

- **LDI-15 · `Config.load`의 `yaml.safe_load`(순수 Python parser)를 CSafeLoader로** (`src/audioanalizer/config.py:536-543`): `Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)`를 골라 `yaml.load(f, Loader=Loader)`를 호출한다. constructor와 resolver는 같은 Python class이고 scanner/parser만 libyaml이 된다. **기각 사유**: 검증 탈락. 코드 사실은 맞다(config.py:543 `yaml.safe_load`, CLI 실행당 1회, `-c`가 있을 때만). 그러나 이득이 run당 10 ms 미만(quick meeting 75 s의 0.01 %)이라 측정 잡음 아래이다. libyaml parser와 PyYAML parser는 tab, 긴 simple key, directive, 비인쇄 문자 같은 경계 문법에서 수용 여부가 갈릴 수 있고 오류 문구(cli.py:40이 그대로 출력)가 달라진다. 저장소의 configs 3개는 테스트로 고정할 수 있어도 사용자가 쓴 임의 YAML의 동등성은 증명할 수 없다. no-loss 규칙에서 얻는 것이 없고 잃을 표면만 생기므로 접는다.
- **LDI-07 · pyannote import chain에서 추론에 쓰이지 않는 패키지를 `importlib.util.LazyLoader`로 지연한다 (stand-in이 아니라 실제 모듈의 지연)** (`src/audioanalizer/pipeline/stages/diarization.py:287-301; src/audioanalizer/_tmimport.py:52-102`): `_tmimport._Finder`와 같은 형태의 finder를 `_load_pyannote_pipeline`의 import 동안만 meta_path 앞에 두고, 정해진 최상위 이름(pandas, matplotlib, optuna)의 spec loader를 `importlib.util.LazyLoader`로 감싼다. 모듈은 진짜 모듈이며 첫 attribute 접근 때 실행된다. import 시점에 `from X import Y`로 접근하는 경우에는 즉시 load되어 이득도 손해도 없다. 실행이 끝났을 때 어떤 이름이 끝까지 load되지 않았는지 기록해 대상 목록을 확정한다. **기각 사유**: 검증 탈락. 인용 수치(thread 7.8 s, pandas, matplotlib, optuna, 메인 대기 0.38 s)는 registry와 맞고 stand-in이 아닌 실제 모듈 지연이라는 각도는 새롭다. 그러나 접는다. (1) `_LazyModule`은 어떤 attribute 접근에도 실행되는데 이 pipeline의 load 경로에 `inspect.stack`이 있어 import가 임계 thread 안에서 자리만 옮긴다(CPython inspect.py에 근거한 정적 판단, 미측정). (2) `from X import Y`와 submodule import는 즉시 load라 이득이 없다. (3) 지연 실행 시점이 메인이나 stt-imports thread로 흩어지면 R4의 `FRONT_LOADS` 직렬화와 R6의 기각 사유(동시 import의 부분 초기화 모듈)가 되살아나고, LazyLoader의 thread 경합 수정이 MSI의 3.12 patch 버전에 들어 있는지는 확인 불가이다. (4) 선택 의존성의 ImportError가 `try: import` 자리가 아닌 임의의 attribute 접근에서 터져 STAGE_FAILED 경로가 달라진다. 굳이 살리려면 `-X importtime`과 load 종료 시점의 미실행 모듈 목록을 먼저 재야 하지만 기대 이득이 없다.
- **LDI-12 · prosody child를 ingest 직후 미리 띄워 기동(1.75 s)을 front와 겹치고 60 s 미만 파일에도 child를 쓴다** (`src/audioanalizer/pipeline/runner.py:150,215-225,280; src/audioanalizer/_child_stage.py:36-65,148-170; src/audioanalizer/pipeline/stages/prosody.py:78-80,137-141`): `_BOOT`가 argv로 받은 stage 모듈을 stdin을 읽기 전에 import하도록 바꾸고, STT backend가 none이 아니고 prosody stage가 있으면 ingest 직후(`_start_prefetches`와 같은 지점) child를 띄워 오디오 바이트까지 미리 보낸다. diarization 결과가 든 header는 지금처럼 STT 시작에서 보낸다. `child_worth`가 거짓이면 `close()`한다. 기동이 front에 숨으므로 `CHILD_MIN_SEC`를 측정으로 낮춘다. **기각 사유**: 기존 기각 사유 유효. 코드 인용(STT 시작에서 Popen, CHILD_MIN_SEC 60.0, 기동 1.75 s와 108 MB)은 registry와 일치하지만 '기동을 front에 겹치면 R34의 사유가 약해진다'는 전제가 틀렸다: 기동은 이미 GPU에 묶인 STT 뒤에 숨어 있고 R34의 사유는 wall이 아니라 core 1.75 s와 RAM이다. 선기동은 front(VAD worker 4개와 GIL에 묶인 import chain이 CPU를 쓰는 critical path)에 프로세스 하나를 더 얹고, diarization이 비면 child를 버리며, protocol을 오디오 먼저 보내는 형태로 바꿔야 해서 위험만 더한다. 임계값을 낮추는 쪽도 짧은 파일에서 합산 peak RAM이 108 MB 이상(2.3-2.7 GB 항목의 4-5 %) 늘어 '증가 없음 선호'에 어긋난다. quick suite에는 runner를 거치는 60 s 미만 항목이 없어 측정 가능한 이득도 없다. 굳이 살린다면 선기동 없이 CHILD_MIN_SEC만 30 s로 낮춘 A/B(30 s와 59 s 파일의 wall, 합산 RAM)가 유일한 잔여이며 C급이다.

## 6.3 ingest · 미디어 디코딩 · VAD

### 6.3.1 알고리즘 분석

**[VAD] VAD**

**VAD 알고리즘 분석**

**`Vad.__call__` (vad.py:69-93)**: 실행당 1회 돈다. silero 로드가 실패하면 `BACKEND_FALLBACK` 경고 후 `energy_vad`로 간다. 모델은 stage 인스턴스에 보관된다(95-101).

**`silero_regions` (107-144)**: ingest가 항상 16 kHz mono를 주므로(ingest.py:28, 83) resample 분기(116-120)와 8 kHz 경로는 파이프라인에서 실행되지 않는다. 1차 pass(`_silero_spans`) → 2차 pass(`_rescan_gaps`) → 정렬 → `SpeechRegion` 순서다. 창 수는 n = ceil(16000·T/512), 분당 1,875개다.

**`SileroBatch._probs` (_silero_batch.py:129-146)**: 파형 전체를 `padded`로 복사(64 KB/초)하고 [n, 576] unfold view를 512창 block으로 자른다. front(`_front`: reflect pad, GEMM STFT, conv+ReLU 4단, 창당 약 55만 MAC)는 최대 4 worker에 slice로 나뉘고, 메인 스레드는 `_steps`(TorchScript 안의 창별 `torch.lstm_cell`)를 돈다. R48의 분해로 front는 한 스레드 87.7 µs/창(2.54 s / 28,974창), LSTM은 40.7 µs/창(1.18 s)이다. 다음 block의 front가 LSTM과 겹치므로(lookahead 1 block) 긴 구간은 직렬 LSTM에 묶인다: 257,832창 11.6 s = 45 µs/창, 오디오 1분당 약 84 ms, 100분당 약 8.4 s다. 시간 O(T), 메모리는 block당 약 10 MB + `padded`다. block을 키워도 시간은 같다(R47: 256-8192 동일): 비용은 호출 수가 아니라 step 안의 ATen 연산(addmm 2회, chunk, sigmoid/tanh 5회, mul/add)의 dispatch와 임시 텐서에 있다. 따라서 "더 적고 큰 호출"로 얻을 것은 없다.

**`_rescan_gaps` (194-210)**: 1차 pass가 침묵으로 본 2 s 이상의 구간 각각을 새 상태로 다시 돈다. 구간마다 `probs`를 따로 부르므로 512창(16.4 s) 미만 구간은 front와 LSTM이 겹치지 않고, 128창(4.1 s) 미만 구간은 worker 1개만 쓴다. 짧은 구간의 창당 비용은 63-128 µs로 1차 pass(45 µs)의 1.4-2.9배다. silero의 span 경계는 512의 배수 ± `speech_pad` 480 샘플이므로(가정: silero-vad 6의 padding 규칙, .venv는 읽지 않았다) 구간의 창 격자는 1차 pass 격자와 480 샘플 어긋난다. STFT frame 위치도 맞지 않아 1차 pass의 front 출력은 재사용할 수 없다. 예외는 파일 맨 앞 구간(시작 0)이다: 마지막 부분 창을 뺀 모든 창이 1차 pass와 같은 입력, 같은 0 상태에서 나온다.

**span 후처리**: `probs(...).tolist()` 뒤 silero의 `get_speech_timestamps_from_probs`가 Python 상태 기계를 창마다 한 번 돈다(O(n), GIL 보유).

**`batched()` (181-206)**: 모델 객체당 1회, 2 s 신호(63창)를 batched 경로와 `audio_forward`(이 모델의 첫 TorchScript 실행) 양쪽으로 돌려 `torch.equal`로 확인한다. 1차 pass 앞에서 직렬로 돈다.

**GIL**: block마다 메인 스레드가 Python 수준 torch 호출 약 12-16개(`cat`, `_steps`, `_decode`의 9개)를, worker는 slice마다 약 20개를 한다. 호출마다 GIL을 놓았다 다시 잡으므로, pyannote import 스레드처럼 GIL을 오래 쥐는 스레드 옆에서 재획득 대기가 쌓인다(R47: batched 1.13 → 1.47 s, 한 번 호출인 `audio_forward`는 2.49 → 2.58 s).

**energy VAD (218-344)**: `frame_rms_db`는 20 ms / 10 ms frame의 strided view를 8192 frame씩 float64로 복사해 제곱, 평균한다(O(T), 초당 100 frame, 표본마다 제곱 2회). `noise_floor_db`는 percentile과 run 길이, `energy_vad`는 frame 전체에 대한 Python 히스테리시스 반복(100·T회) 뒤 영역 수 R에 선형인 병합, 제거, padding이다. laptop profile(cProfile, 1회 측정, 참고용): 60분에 0.575 s, 반복 자체 0.069 s, 20→60분 비율 2.9로 선형이다.

**초선형 항**: 없다. 모든 경로가 T에 선형이고 `sorted`는 span 수에 대한 O(R log R)뿐이다. 남은 비용은 (1) 직렬 LSTM, (2) rescan의 구간별 직렬 실행, (3) GIL 경합 아래의 호출 경계, (4) 프로세스당 고정비(silero import, jit.load, `_steps` script, 자기 검사)다. meeting에서는 VAD가 pyannote import 대기에 가려 critical path 밖에 있고(R48), 발화 세트, CPU-only, 긴 파일에서는 그 위에 있다.

**[MED] 미디어 · ingest**

**MED: 미디어 입력과 ingest**

**흐름.** `Ingest.__call__`(ingest.py:36-107)은 실행당 1회 돈다. `media.probe` → (영상이면 `extract_mp3`) → `media.decode` → `downmix` → `sha256_of` 순서이고 전부 주 스레드에서 직렬이다. prefetch는 ingest가 끝난 뒤에 시작한다(runner.py:290-292). 이 단위에 초선형 항은 없다. 모든 비용은 O(T·채널) 또는 O(파일 크기)다.

**probe.** `sniff`는 64 바이트로 컨테이너를 판정한다. miniaudio 계열은 `*_get_file_info`를 부른다. mp3는 dr_mp3가 프레임 수를 세느라 파일 전체를 읽고(O(파일 크기)), wav / flac / ogg는 헤더만 읽는다. 태그는 순수 Python 파서다. ID3는 태그 본문 전체(표지 포함)를 읽고, mp4는 최상위 box를 seek로 순회하며(O(box 수)), `mp3_bitrate`는 64 KB를 읽어 Python으로 최대 32,768 위치를 훑는다. 그 밖의 형식은 Media Foundation(MF) `probe`(세션 1회 + source reader 1회)다.

**decode.** 스트리밍이다. miniaudio는 파일 자체의 rate와 채널 수로 float32를 32,768 frame씩 낸다(miniaudio는 resample도 채널 변환도 하지 않는다). MF 경로는 `ReadSample` 한 번에 디코더 출력 한 덩이(AAC는 1,024 frame으로 추정)를 낸다. 블록마다 `LevelMeter.push`(float64 변환, K-weighting `sosfilt`, clipping run, 2 s 블록의 4배 oversampling true peak)와 `StreamResampler.push`가 차례로 돈다. resampler는 입력 10 s 블록마다 `resample_poly`를 부른다: Kaiser(β=5) FIR, 2·10·max(up, down)+1 tap(44.1 kHz는 8,821, 48 kHz는 61), 출력 표본당 약 56 / 61 MAC이고 호출마다 필터를 다시 설계한다. 16 kHz 입력은 블록 복사만 한다.

**메모리.** 16 kHz 조각 리스트(64 KB·T·채널) 위에 `np.concatenate`가 같은 크기를 한 번 더 잡는다. peak = 128 KB·T·채널(100분 stereo 1,536 MB, mono 768 MB). 이어 media.py:466이 384 MB 배열 셋(합, 곱, astype 복사)을 차례로 만들어 stereo 768 MB 위에 최대 둘이 겹친다(다시 1,536 MB). 최종 `ctx.audio`는 384 MB다.

**영상 경로의 pass.** (1) MF probe, (2) `_open_audio`의 MF probe 재실행, (3) AAC decode → meter → int16 → MP3 encode(320 kbps 임시 파일), (4) `probe(dst)`의 mp3 전체 scan, (5) `_open_miniaudio`의 같은 scan 반복, (6) mp3 decode + 1,201 frame skip + resample, (7) 원본 sha256. 제품 결정("영상은 mp3로 바꾸고 그 mp3를 분석")이 요구하는 것은 (3)의 decode / encode와 (6)뿐이다. (2), (4), (5)와 블록당 Python / ctypes 호출은 구현 비용이다.

**100분 파일의 바이트와 초(정적 추정, 전부 측정 필요).**

| 단계 | 바이트 | 초 |
|---|---|---|
| 48 kHz stereo mp3 decode | 입력 96-240 MB → float32 2.30 GB(스트림) | 10-20 |
| LevelMeter(48 kHz stereo) | float64 4.6 GB(스트림) | 10-31 (true peak 0-21, loudness 6, clipping 4) |
| resample 48 → 16 kHz | 출력 768 MB (11.7 G MAC) | 5-10 |
| concatenate + downmix | +768 MB, 384 MB × 3 | 약 1 |
| sha256 (240 MB / 1 GB) | 1 MB씩 스트림 | 0.1-0.6 / 0.5-2.5 |
| 영상: AAC decode + MP3 encode | PCM 1.15 GB → mp3 240 MB | 블록 약 281,000개 × 약 150 µs = 약 40 + codec |
| 영상: mp3 scan 2회 | 240 MB × 2 | 0.1-0.3 |

upfirdn 단가는 laptop profile(2,016 호출 2.154 s, 약 0.44 ns / MAC, cProfile 포함)에서 유도했다. quick suite의 입력은 16 kHz라서 resampler와 MF 경로는 campaign에서 한 번도 측정되지 않았다. ingest 0.16-0.24 s [R44]의 대부분은 LevelMeter로 본다.

**주의할 상수.** `DECODE_BLOCK_FRAMES`는 출력에 영향을 준다. `LevelMeter._loudness`가 step 경계를 걸친 에너지를 블록별 부분합으로 더하므로(dsp.py:714-718) 블록 크기를 바꾸면 loudness가 rounding 수준에서 달라진다(E2).

### 6.3.2 후보 요약표

| ID | 제목 | 상태 | 영향 | 정확성 | 공수 | 우선순위 | 기대 효과 |
|---|---|---|---|---|---|---|---|
| MED-03 | decode()가 16 kHz 조각 리스트와 np.concatenate 결과를 동시에 들고 있어 peak가 2배 | 채택 후보 | A | E0 | S | P0 | decode의 일시 peak가 16 kHz 신호 한 벌만큼 준다(100분 mono 768 -> 384 MB, stereo 1,536 -> 768 MB). memcpy와 page fault 한 벌이 없어져 100분 stereo에서 0.2-0.5 s로 … |
| MED-01 | decode / extract_mp3의 블록 루프를 reader -> (LevelMeter // resampler) 스레드 pipeline으로 분리 | 채택 후보 | A | E0 | M | P0 | laptop profile의 measure_levels 3.78 s / 60분(16 kHz mono)을 48 kHz stereo 100분으로 환산하면 meter가 최대 약 38 s다(true peak는 조용한 block을 건너뛰므로 실제 음성에서는 … |
| MED-02 | MF 경로: AAC frame 하나(약 1,024 frame)마다 도는 Python / ctypes 연쇄를 32,768 frame 단위로 묶기 | 채택 후보 | A | E1 | M | P0 | 영상(과 MF로 읽는 audio) 입력에만 해당하고 quick suite에서는 0이다. 블록당 Python 비용 약 150 µs는 추정이며, sink writer의 encoder가 다른 thread에서 병목이면 wall 이득은 0에 가깝고 동기면 1… |
| LME-11 | 스테레오 downmix의 중복 전체 길이 사본 2개를 없앤다 | 채택 후보 | B | E1 | XS | P1 | 스테레오 입력에서만 전체 길이 pass 2회와 할당 2회가 줄어 100분에 약 0.1-0.3 s다(정적 추정). 동시에 사는 임시 배열은 최대 2개라 순간 사용은 배열 1개분(분당 3.84 MB: 5분 -19 MB, 100분 -384 MB)만 줄고,… |
| MED-06 | sha256_of를 decode와 겹치는 스레드로 옮기고 hashlib.file_digest로 교체 | 채택 후보 | B | E0 | XS | P1 | 해시 시간 전체가 decode 뒤로 숨는다: 약 10 MB 입력(quick meeting으로 가정) 0.01-0.04 s, 100분 mp3(100-240 MB) 0.1-0.6 s, 1 GB 영상 0.5-2.5 s(SHA 확장이 없고 throttlin… |
| MED-07 | LevelMeter의 true peak와 loudness + clipping을 서로 다른 소비자로 분리 | 채택 후보 | B | E0 | S | P1 | profile의 2.58 s는 모든 2 s block을 resample한 합성 음성 값이고, 실제 녹음은 dsp.py:732의 skip으로 더 적게 든다. 16 kHz 5분은 0.05 s 이하다(MSI ingest 전체가 0.16-0.24 s, cr… |
| MED-08 | mp3 전체 frame scan이 중복: probe와 _open_miniaudio가 각각 실행하고, 영상 경로의 probe(dst)는 쓰지 않는 duration… | 채택 후보 | B | E1 | S | P1 | scan 1회는 240 MB를 page cache에서 읽고 frame header 약 25만 개를 넘기는 일이라 0.1-0.3 s로 추정한다(미측정). 100분 mp3 입력은 1회(0.1-0.3 s), 100분 영상은 2회(0.2-0.6 s)가 줄고… |
| VAD-01 | rescan 구간을 한 번에 넘겨 front를 구간 경계 너머로 미리 돌리고 구간별 LSTM을 worker에 분산 | 채택 후보 | B | E1 | M | P2 | 창당 비용의 재계산은 맞다(front 87.7 µs, LSTM 40.7 µs; 구간 길이별 128 / 85 / 70 / 63 µs, 1차 pass 45 µs). rescan 5,000-7,900창이면 지금 0.31-1.0 s, 방식 A로 약 0.2-… |
| VAD-02 | block과 slice당 Python 수준 torch 호출을 1-2개로 묶어 GIL 재획득 대기를 줄임 | 채택 후보 | B | E1 | M | P2 | 경합 아래 VAD stage 시간의 상한은 약 0.45 s로, analyst의 0.25 s보다 크다(meeting: GIL-busy thread 옆 0.86 s, 실행 안 0.896 s 대 단독 4 worker 약 0.41 s = 1.31 s x 9… |
| VAD-04 | 긴 mono 파일: decode block이 들어오는 대로 1차 pass를 진행(ingest와 겹침) | 채택 후보 | B | E1 | L | P2 | 1차 pass 창당 45 µs(257,832창 11.6 s)에서 100분 약 8.4 s는 맞지만, 절감은 min(decode 시간 - silero 로드와 자기 검사, 8.4 s)이고 ingest 뒤 main 경로(vad + audio_quality … |
| MED-09 | 영상 한 개에 MF probe 2회, source reader 3회, MFStartup / MFShutdown 4회 | 채택 후보 | C | E0 | XS | P2 | 없어지는 것은 MF 입력 하나당 source reader 생성 1회와 MFStartup / MFShutdown 1-3회로 0.02-0.15 s로 추정한다(미측정; 길이와 거의 무관하고 moov 크기에 따른다). quick suite는 0이다. |
| MED-12 | rate가 같을 때 StreamResampler.push가 모든 블록을 한 번 더 복사 | 채택 후보 | C | E1 | XS | P2 | 100분 16 kHz mono는 384 MB memcpy 약 0.04-0.1 s, 48 kHz stereo 영상 extract는 2.3 GB 약 0.25-0.4 s, quick meeting은 약 5 ms다. RAM은 변하지 않는다(사본 대신 같은 … |
| MED-13 | 같은 파일을 probe와 decode에서 7-8번 열고, 영상이 아니어도 임시 폴더를 만들며, mp3_bitrate는 Python으로 header를 탐색 | 채택 후보 | C | E1 | XS | P2 | open 2회와 mkdtemp / rmtree 1회로 실행당 약 1-5 ms이고, ingest는 pyannote import 옆이라 wall 이득은 0이다. header 탐색은 보통 ID3v2 바로 뒤 위치 0에서 끝나므로 최악의 경우(8-10 ms… |
| MED-14 | mp4 태그 순회가 세 태그를 다 찾은 뒤에도 최상위 box 전부를 seek | 채택 후보 | C | E1 | XS | P2 | title, artist, date가 모두 있는 fragmented mp4에서만 warm 기준 30-60 ms이고, 일반 mp4(top-level box 3-5개)와 태그가 일부만 있는 파일은 0이다. buffering=0은 seek와 read의 s… |
| VAD-11 | rescan 구간: 최대 확률이 threshold 미만이면 `.tolist()`와 `from_probs` 생략 | 채택 후보 | C | E1 | XS | P2 | `.tolist()` 창당 약 0.03 µs와 상태 기계 창당 약 0.3-0.5 µs(정적 추정, 측정 없음)로 rescan 5,000-7,900창에 2-4 ms다. 35-59 s짜리 항목에서 측정 noise 아래라 A/B로 확인할 수 없다. |
| VAD-15 | energy VAD: audible mask와 `db[audible]`을 한 번만 만들고 percentile 10, 90을 한 호출로 | 채택 후보 | C | E1 | XS | P2 | 36만 frame에서 mask 1회, fancy-index 사본 1회, partition 1회가 빠져 60분당 약 2-5 ms(정적 추정)이고 5분 파일에서는 0.5 ms 미만이다. energy backend에만 해당하며 측정 noise 아래다. |
| VAD-16 | 파이프라인에서 도달하지 않는 resample 분기의 이중 복사와 낡은 주석 | 채택 후보 | C | E0 | XS | P2 | 파이프라인에서는 0이다: `silero_regions`의 호출자는 vad.py:85와 test뿐이고(bench, scripts에 없음) ingest.py:83이 항상 16000을 준다. 직접 호출에서만 전체 길이 float32 사본 1개(초당 64 … |
| MED-05 | 16 kHz mono 입력: LevelMeter를 ingest 뒤의 스레드로 미루고 audio_quality에서 join | 채택 후보 | C | E1 | S | P2 | 상한은 ingest 0.16-0.24 s(R44) 중 meter 몫 약 0.1-0.15 s다. meter thread가 GIL-bound인 pyannote import thread와 VAD 옆에서 돌면 느려지고(R44: load thread 옆 in… |
| MED-10 | StreamResampler._run이 10 s 블록마다 FIR을 다시 설계하고 buffer 전체를 concatenate | 채택 후보 | C | E1 | S | P2 | firwin 재설계는 44.1 kHz(8,821 tap) 100분에 0.1-0.3 s, 48 kHz(61 tap)는 약 0.04 s다. buffer 사전 할당은 memcpy 양이 같아(push 때 한 번 복사) 3.5 MB 할당과 page fault… |
| VAD-03 | `batched()`의 자기 검사(63창 + 첫 `audio_forward`)를 1차 pass와 동시에 실행 | 채택 후보 | C | E0 | S | P2 | 상한은 자기 검사 시간(추정 0.1-0.3 s, 미측정)이고 fresh process당 1회다. quick 항목의 wall 이득은 0으로 본다: front가 pyannote import에 묶여 있다(R48: VAD -0.77 s에도 front 12.… |
| VAD-05 | 개발 루프 전용: VAD span을 ingest의 sha256 key로 디스크에 보관(opt-in) | 채택 후보 | C | E1 | S | P2 | 제품(기본 설정, 첫 실행)에서는 0이다. opt-in warm 재실행에서도 meeting은 wall 0이다(R48: VAD 1.66 -> 0.90 s에도 front 12.82 -> 12.83 s, pyannote 대기에 가려짐). 발화 세트(run… |
| VAD-08 | `_probs`의 파형 전체 복사(`padded`) 제거: 첫 block과 마지막 block만 zero-pad | 채택 후보 | C | E0 | S | P2 | VAD 중 일시 RAM이 64 KB/초 준다(5분 -19 MB, 100분 -384 MB). 복사 시간은 100분에 약 0.1-0.2 s(추정)이다. VAD 시점은 peak RAM(STT 단계)이 아니고 quick meeting에서는 critical … |
| VAD-13 | energy VAD `frame_rms_db`: 표본 제곱을 한 번만 하고 strided view에서 바로 평균 | 채택 후보 | C | E1 | S | P2 | laptop profile에서 `energy_vad`가 60분에 0.575 s(자기 시간 0.069 s)이므로 `frame_rms_db`는 0.5 s 이하이고(profile 목록에 함수 자체의 행은 없어 정확한 몫은 확인 불가), 30-45 %면 6… |
| VAD-14 | energy VAD 히스테리시스 상태 기계를 numpy로(마지막 사건 index의 누적 최대) | 채택 후보 | C | E1 | S | P2 | energy backend(model-free 또는 Silero 로드 실패)에서만 60분당 약 0.05-0.07 s다(laptop profile의 energy_vad self 0.069 s가 상한이고, 36만 frame x 약 0.2 µs와 맞는다)… |
| VAD-07 | LSTM 입력측 addmm(W_ih·x + b_ih)을 front worker로 옮기고 직렬 step은 재귀측만 계산 | 채택 후보 | C | E1 | M | P3 | 직렬 step에서 addmm 하나(65.5k MAC, 약 5-10 µs 추정)가 빠지고 TorchScript 연산 약 10개가 늘어 순이익은 -5 ~ +15 %로 부호부터 불확실하다. meeting은 VAD 시간 ±0.05 s(wall 0), 100… |
| VAD-09 | 파일 맨 앞 rescan 구간: 1차 pass의 확률을 재사용하고 마지막 부분 창만 계산 | 채택 후보 | C | E1 | M | P3 | 식 (31.25·L - 512)창 x 45-63 µs는 맞다: 맨 앞 침묵이 16.4 s 미만이면 block 0을 다시 돌아 절감이 0이고, 60 s에서 0.06-0.09 s다. quick suite 여섯 항목에서는 0으로 추정되고, VAD-01이 … |
| LGP-03 | CPU-only 모드에서 silero import가 남긴 torch 1-thread 설정이 모든 모델 forward에 상속된다 | 조건부(E3) | S | E3 | S | X | GPU 모드(측정된 예산 전부)와 model-free에서는 0이다. CPU-only 모드에서 전제(R41)가 맞으면 행렬곱 위주 forward가 1 -> 6 core로 수 배 빨라질 수 있으나, CPU-only 기준 측정이 전혀 없어 수치는 확인 불… |
| VAD-06 | [E3 주의] 창별 `lstm_cell` 반복을 block당 `torch.lstm` 한 번으로 | 조건부(E3) | B | E3 | S | X | oneDNN 경로의 속도는 미측정이다. 산술(131k MAC/창)만으로 창당 약 10-25 µs가 남는다고 보면 LSTM 1.18 s -> 0.3-0.7 s(28,974창)다: meeting은 VAD 시간 -0.15-0.25 s(wall 0), 10… |
| MED-15 | wav_tags가 홀수 길이 LIST chunk 뒤의 pad 바이트를 건너뛰지 않음 | 조건부(E3) | C | E3 | XS | X | 속도 이득은 0이다. 홀수 크기 LIST가 LIST/INFO 앞에 있는 비표준 wav에서만 tags가 바뀐다. |
| MED-16 | 영상의 끝 trim이 audio track이 아니라 컨테이너 전체 길이를 기준으로 함 | 조건부(E3) | C | E3 | S | X | 속도와 메모리 이득은 없다. 영상 입력에서 신호 끝 수십 ms와 duration_sec이 바뀌는 정확성 변경이다. |
| VAD-10 | `_steps`: step마다의 `e[t:t+1]` slice를 block당 한 번의 unbind로 | 기각 | C | E1 | XS | - | 순이익은 창당 약 0.1-0.5 µs(40.7 µs의 1 % 안팎, 추정)다: `unbind`도 창마다 view를 만들어 slice 비용이 옮겨질 뿐이다. quick meeting 9,171창에서 0.005 s 이하(wall 0), 100분에 0.0… |
| VAD-12 | Silero 모델을 stage 인스턴스가 아니라 프로세스 단위로 보관 | 기각 | C | E0 | XS | - | 제품 경로에서는 0이다: `DEFAULT_STAGES`가 모듈 수준 tuple이라 `Vad` 인스턴스가 이미 프로세스당 하나이고(stages/__init__.py:20-22, runner.py:253), run_asr도 `Vad()`를 프로세스당 한… |
| MED-11 | keep_mp3: 임시 mp3를 통째로 복사한 뒤 임시 폴더에서 다시 읽고 지움 | 기각 | C | E0 | S | - | keep_mp3를 준 영상에서만 든다: 320 kbps 100분 = 240 MB 복사 약 0.2-0.5 s(NVMe, 정적 추정)로 그 run 전체의 0.1 % 미만이고, 그 밖의 모든 실행은 0이다. |
| MED-17 | 같은 파일의 반복 실행을 위한 선택형 ingest 디스크 캐시(파일 stat key) | 기각 | C | E3 | M | - | 기본값(끔)에서는 0이다. 켠 반복 실행에서 quick suite 항목당 ingest 0.16-0.24 s(R44)가 상한이고, 긴 압축 입력의 25-60 s는 측정이 없어 확인 불가다. |
| MED-04 | downmix의 mono 합성 한 줄이 전체 길이 배열 3개를 차례로 할당 | 중복 | A | E0 | XS | - | downmix 순간의 peak가 384 MB 준다(100분 stereo: 768 + 2 x 384 = 1,536 -> 1,152 MB). 384 MB 할당과 쓰기 2회분으로 0.2-0.3 s로 추정한다(미측정). decode의 peak도 1,536 … |
| LCP-10 | 원본 파일의 sha256 을 decode 뒤에 직렬로 하지 않고 decode 옆 thread 에서 계산한다 | 중복 | B | E0 | XS | - | MED-06과 같다: 약 10 MB 입력 0.01-0.04 s, 100분 mp3 0.1-0.6 s, 1 GB 영상 0.5-2.5 s(느린 CPU는 최대 약 4 s)가 decode 뒤로 숨는다. |
| LME-12 | 입력 파일의 sha256을 디코드와 나란히 스레드에서 계산한다 | 중복 | B | E0 | XS | - | sha256 0.4-2 GB/s 가정(측정 없음)으로 quick meeting의 약 10 MB 입력은 0.005-0.025 s라 quick suite에서는 측정 불가 수준이고, 1 GB급 파일에서 0.5-2.5 s다. ingest가 끝나야 `_sta… |

상태별: 채택 후보 26, 조건부(E3) 4, 기각 4, 중복 3 (합계 37)

### 6.3.3 채택 후보 상세 (영향 S · A · B)

#### MED-03 · decode()가 16 kHz 조각 리스트와 np.concatenate 결과를 동시에 들고 있어 peak가 2배
- **등급**: 영향 A · 정확성 E0 · 공수 S · 우선순위 P0 · 분류 memory-ram · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/media.py:231,245-249`
- **현재 동작**: `pieces`에 모든 조각을 쌓고 `x = np.concatenate(pieces)`(media.py:247)로 한 번 더 복사한다. 함수가 끝날 때까지 둘 다 살아 있다. peak = 2 x 64 KB x T x 채널: 100분 stereo 1,536 MB, mono 768 MB다.
- **제안**: `_open_audio`가 예상 frame 수(miniaudio `info.num_frames`, ogg와 MF는 duration x sr)를 함께 내고, decode가 `np.empty((ceil((n - skip) * up / down) + 여유, channels), float32)`에 조각을 바로 써 넣는다. 넘치면 1.5배로 키우고, 끝에서 `out[:pos]`를 돌려준다. 남는 용량이 1 %를 넘을 때만 복사로 줄인다. 예상치가 없으면 지금 경로를 쓴다.
- **기대 효과**: decode의 일시 peak가 16 kHz 신호 한 벌만큼 준다(100분 mono 768 -> 384 MB, stereo 1,536 -> 768 MB). memcpy와 page fault 한 벌이 없어져 100분 stereo에서 0.2-0.5 s로 추정한다(미측정). stereo는 downmix의 peak도 1,536 MB(MED-04)라 둘을 함께 해야 stage peak가 1,152 MB로 내려간다. (분석가 원추정: ingest의 일시 peak가 64 KB x T x 채널만큼 준다(100분 stereo 768 MB, mono 384 MB). 768 MB memcpy와 새 page fault 약 0.3-0.6 s도 없어진다(측정 필요). GPU mode에서는 ingest가 실행 전체의 peak가 아닐 가능성이 높고, model-free / CPU-only의 긴 파일에서는 실행 peak일 수 있다(그 경우 S).; 근거 유형: 정적 추정)
- **무손실 근거**: 같은 조각 값을 같은 순서로 다른 컨테이너에 담을 뿐이다.
- **잃을 수 있는 것**: duration이 크게 틀린 파일에서 과할당이 생긴다(1 % 초과 시 복사로 축소: 지금보다 나빠지지 않는다). 반환 배열이 약간 큰 buffer의 view가 된다.
- **검증 방법**: 기존 test_media의 decode 테스트에 `array_equal` 비교를 추가하고 예상치가 과소 / 과대 / 없음인 세 경우를 검사한다. 100분 stereo wav에서 peak working set을 A/B한다.
- **선행 기록**: R44 (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. pieces와 concatenate 결과가 함께 살아 있는 것(231-247)과, astype(copy=False)와 ascontiguousarray가 복사하지 않는 것(248-249)을 확인했다. 예상치가 작을 때 1.5배로 키우면 옛 buffer와 새 buffer가 겹쳐 지금의 2배보다 나쁜 2.5배가 된다: 넘치면 채운 배열을 첫 조각으로 두고 지금의 list 경로로 이어 가야 한다. 과대 할당은 view로 남기지 말고 `out.resize(refcheck=False)`로 줄이면 남는 용량이 실행 내내 유지되지 않는다. wav / flac은 frame 수가 정확하고, mp3 / ogg / MF는 근사라 과소, 과대, 없음 세 경우의 array_equal 테스트가 필요하다. ingest의 일시 peak가 실행 전체의 peak인지는 알 수 없다(GPU mode에서는 모델 쪽이 클 가능성이 높다): 100분 stereo의 peak working set을 먼저 재야 한다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 없을 것으로 예상(테스트 필요). 독립 추정: 6,000 s x 16,000 x 4 B = 채널당 384 MB다. 지금은 pieces와 concatenate 결과가 함께 살아 mono 768 MB, stereo 1,536 MB이고 제안 뒤에는 384 / 768 MB다(일시 peak 384 / 768 MB 절감). 시간 이득은 사실상 0이다: 조각을 `out`에 써 넣는 memcpy가 concatenate의 memcpy를 그대로 대신하고(같은 byte 수, 같은 새 page), resample_poly에는 `out=`이 없어 조각 할당도 그대로 남는다. 남는 것은 차가운 768 MB를 다시 읽지 않는 0-0.1 s 정도다. finding의 0.3-0.6 s와 1차 검증의 0.2-0.5 s는 과대이고, quick suite는 0이다. 값의 동일성은 구조상 성립한다(조각은 이미 float32이고 mono는 지금도 view를 돌려준다: media.py:249, ingest.py:74). 가장 큰 손실 시나리오는 예상 frame 수가 거짓인 파일이다: data 크기가 0xFFFFFFFF인 streaming wav나 duration이 틀린 MF container에서 `np.empty`가 수 GB를 요청하면, overcommit이 없는 Windows에서는 손대지 않은 page도 commit에 잡혀 지금은 잘 읽히는 파일이 MemoryError로 죽을 수 있다. guard: 예상치를 파일 크기로 상한 검증하고, 비현실적이거나 MemoryError면 지금의 list 경로로 간다. 과대 추정 때 '1 % 초과 시 복사'는 buffer(est) + 복사본(pos)로 commit이 지금의 2배보다 커지므로 복사하지 말아야 하고, `resize(refcheck=False)`가 Windows realloc에서 제자리 축소인지는 확인 불가라 MSI에서 확인해야 한다. 과소 추정은 1.5배 확장이 아니라 채운 배열을 첫 조각으로 두고 list 경로로 넘겨야 2배를 넘지 않는다. stereo는 downmix의 peak(1,536 MB)가 그대로라 단독으로는 stage peak가 줄지 않고, ingest가 실행 전체의 peak인지는 측정이 없어 확인 불가다(GPU mode의 peak RAM은 모델 쪽일 가능성이 높다). 과소 / 과대 / 없음 / 0 frame의 array_equal 테스트와 100분 stereo의 peak working set 및 commit A/B가 필요하다.

#### MED-01 · decode / extract_mp3의 블록 루프를 reader -> (LevelMeter || resampler) 스레드 pipeline으로 분리
- **등급**: 영향 A · 정확성 E0 · 공수 M · 우선순위 P0 · 분류 concurrency · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/media.py:231-246,406-425; src/audioanalizer/dsp.py:669-682,727-739; src/audioanalizer/pipeline/runner.py:290-292; src/audioanalizer/winmf.py:443-477`
- **현재 동작**: `for block in blocks:`(media.py:237-245)가 블록마다 디코더 read, `meter.push(block)`, `rs.push(block)`을 한 스레드에서 차례로 실행한다. 세 일은 서로의 결과를 읽지 않는다. 100분 48 kHz stereo mp3에서 decode 10-20 s + meter 10-31 s + resample 5-10 s가 직렬로 더해진다(정적 추정). ingest 동안 다른 스레드는 없다(prefetch는 runner.py:292에서 ingest 뒤에 시작).
- **제안**: reader 스레드가 `_open_audio` context 전체(MF의 CoInitializeEx 포함)를 소유하고 skip_frames를 적용한 블록을 maxsize 8의 `queue.Queue` 둘에 같은 순서로 넣는다. meter 스레드는 한 큐에서 `meter.push`를, 주 스레드는 다른 큐에서 `rs.push`를 실행해 조각을 모은다. 예외는 큐로 전달하고 취소 flag로 나머지를 멈춘다. 예상 길이 30 s 미만이면 지금의 직렬 루프를 쓴다. extract_mp3의 `pcm()`은 meter만 별도 스레드로 뺀다.
- **기대 효과**: laptop profile의 measure_levels 3.78 s / 60분(16 kHz mono)을 48 kHz stereo 100분으로 환산하면 meter가 최대 약 38 s다(true peak는 조용한 block을 건너뛰므로 실제 음성에서는 더 작다). 절감은 min(meter, decode + resample)로 mp3는 8-25 s, wav / flac은 5-10 s로 추정하며, sosfilt / upfirdn / cffi가 GIL을 풀 때만 성립한다(미측정). quick suite는 0이다. (분석가 원추정: 100분 48 kHz stereo: 직렬 25-61 s -> max(decode, meter, resample) 약 12-31 s, 즉 13-30 s 절감(오디오 1분당 0.13-0.3 s). quick suite(16 kHz)는 0이다. sosfilt / upfirdn / cffi 호출이 GIL을 푸는지에 달려 있다: 측정 필요(2 스레드 scaling).; 근거 유형: 정적 추정)
- **무손실 근거**: meter와 resampler가 각각 같은 블록을 같은 순서로 받는다. 연산과 입력이 같고 스케줄만 바뀐다.
- **잃을 수 있는 것**: COM 객체는 만든 스레드에서 쓰도록 reader 스레드가 context를 소유해야 한다. 소비자가 죽은 채 큐가 차면 교착하므로 취소 flag와 timeout put이 필요하다. 짧은 파일은 스레드 시작 비용만 늘어 길이 기준으로 꺼야 한다. RAM은 큐 2개 x 8블록(약 4 MB) 증가한다.
- **검증 방법**: 44.1 / 48 kHz stereo mp3, flac, mp4 fixture에서 pcm과 Levels(steps, true peak, clipping spans)가 직렬 경로와 `array_equal`인지 검사한다. MSI에서 60분 44.1 kHz mp3의 ingest timer와 quick suite 6개(느려지지 않음)를 A/B한다.
- **선행 기록**: R44(측정만 있음), R34(짧은 오디오의 병렬화 비용), R136 (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 직렬 루프(237-245, 412-419)와 prefetch가 ingest 뒤에 시작하는 것(runner.py:291-292)은 맞지만, 100분의 시간 분해는 측정이 아닌 추정이다. miniaudio와 MF의 block은 매번 새 buffer여서(winmf.py:487-491; resample 경로가 이미 view를 보관한다, media.py:340) 큐로 나눠도 값은 같다. 손실 위험은 속도다: MF block은 약 1,024 frame이라 100분에 28만 번의 큐 전달이 생기므로 32,768 frame 이상으로 묶은 뒤에만 넘겨야 한다(MED-02가 먼저다). 16 kHz mono(quick suite 전부, ingest 0.16-0.24 s)는 얻을 것이 없고 GIL 대기만 늘 수 있어, 길이 30 s가 아니라 'resample이 필요하거나 stereo이고 수 분 이상'으로 gate해야 한다. 예외 전달, 취소, meter.result() 전의 join, 임시 폴더 정리를 테스트하고, MSI에서 60분 44.1 kHz stereo mp3의 ingest와 quick suite 6개를 A/B해야 한다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 없을 것으로 예상(테스트 필요). 독립 추정: meter는 laptop profile의 measure_levels 3.78 s / 57.6M sample(16 kHz mono 60분, cProfile) = 약 66 ns/sample-channel이므로 48 kHz stereo 100분(576M sample-channel)에 상한 약 38 s다. 그중 true peak 몫(2.58 s -> 약 26 s)은 dsp.py:732의 gate가 실제 음성에서 대부분의 block을 건너뛰므로 현실값은 12-20 s로 본다. decode 10-20 s(dr_mp3 300-600x realtime 가정)와 resample 5-10 s(출력 96M frame x 2 ch x 61 tap)는 가정이다. 절감 = 합 - max = (27-50) - (12-20)이고 GIL 손실을 빼면 100분 48 kHz stereo mp3에 약 10-25 s다(미측정). wav / flac은 decode가 1-3 s라 5-10 s, 16 kHz mono와 quick suite 6개는 0이다. 영상 입력은 extract_mp3에서 meter 몫만(encoder thread가 병목이면 0), 임시 mp3의 decode에서 min(decode, resample) 5-10 s다. 값은 같다: meter.push는 float64 복사본만 쓰고(dsp.py:670) rs.push는 block을 고치지 않으며(media.py:333-340), ingest는 prefetch보다 앞이라(runner.py:291-292) 이미 채택된 overlap이 이 시간을 가리고 있지도 않다. 가장 큰 반론은 속도다: 이득은 sosfilt / upfirdn / cffi가 GIL을 푼다는 미확인 가정에 달려 있고, MF 경로의 1,024-frame block에서는 numpy 호출이 µs 단위라 세 스레드가 GIL만 다투어 직렬보다 느려질 수 있으므로 MED-02의 묶음이 선행 조건이다. 손실 시나리오 1: 예외나 Ctrl-C 때 reader thread가 임시 mp3를 연 채 남으면 Windows에서 TemporaryDirectory 정리가 조용히 실패해(ingest.py:51, ignore_cleanup_errors=True) 사용자 음성 파일이 temp에 남는다: finally에서 취소 후 reader를 join해야 한다. 손실 시나리오 2: `meter.result()`가 decode 밖에서 불리므로(ingest.py:86) decode가 반환하거나 예외를 내기 전에 meter thread를 반드시 join해야 한다. COM은 MTA라(winmf.py:251, CoInitializeEx(None, 0)) reader thread가 `_open_audio` 전체를 소유하면 가능하다. gate는 '30 s 미만'이 아니라 'resample이 필요하거나 압축 codec이고 수 분 이상'이어야 16 kHz mono와 짧은 clip이 느려지지 않으며, MSI에서 2-thread scaling과 quick suite 6개를 먼저 잰다.

#### MED-02 · MF 경로: AAC frame 하나(약 1,024 frame)마다 도는 Python / ctypes 연쇄를 32,768 frame 단위로 묶기
- **등급**: 영향 A · 정확성 E1 · 공수 M · 우선순위 P0 · 분류 io · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/winmf.py:132-139,443-495,574-588,633-646; src/audioanalizer/media.py:232-245 (decode도 MF 블록을 그대로 소비),336-339,412-419,432-433; src/audioanalizer/dsp.py:669-682,710-725,741-767`
- **현재 동작**: `AudioReader.blocks`는 ReadSample마다 블록 하나를 낸다. 블록마다 `_vcall` 6회(매번 `ctypes.cast`와 `proto(vtable[index])` 새 객체: winmf.py:138-139), `meter.push`(sosfilt wrapper, 채널당 `bool_runs` 등 numpy 호출 약 25회), `rs.push`, `_to_int16`(임시 배열 4개), `pcm.tobytes()` + `_write_sample`(COM 호출 11회)이 돈다. 48 kHz AAC 100분이면 약 281,000블록 x 약 150 µs = 약 40 s로 추정한다. 블록 크기와 단가는 측정 필요다.
- **제안**: (a) `blocks()`가 연속한 sample의 `raw`를 모아 누적 frame이 DECODE_BLOCK_FRAMES 이상이거나 gap / EOS일 때 `b"".join`으로 한 블록을 내고 원래 경계 목록을 함께 준다. (b) `LevelMeter.push_many(x, bounds)`를 둔다: sosfilt, `_clipping`, true-peak 대기열은 묶음에 한 번, step 에너지 회계(need / first / `_frames_to_steps`)만 원래 경계별 `e[a:b]`로 반복한다. (c) `_to_int16`과 WriteSample은 묶음 단위로 하고 `ctypes.memmove(ptr, pcm.ctypes.data, nbytes)`로 `tobytes` 복사를 없앤다. (d) `_vcall`은 `POINTER(POINTER(c_void_p))`와 ReadSample argtypes를 모듈 상수로 두고 (vtable 주소, index)별 함수 객체를 캐시한다.
- **기대 효과**: 영상(과 MF로 읽는 audio) 입력에만 해당하고 quick suite에서는 0이다. 블록당 Python 비용 약 150 µs는 추정이며, sink writer의 encoder가 다른 thread에서 병목이면 wall 이득은 0에 가깝고 동기면 100분당 약 30 s까지다: 100분 영상당 0-35 s(12분 mp4에서 0-4 s)로 보고 측정이 먼저다. (분석가 원추정: 약 281,000 -> 8,800블록: meter / int16 / write 쪽 약 130 µs x 272,000 = 약 35 s, vcall 캐시 약 1 µs x 6 x 281,000 = 약 1.7 s 절감, 경계별 회계 약 5 µs x 281,000 = 1.4 s가 남는다. 100분 영상당 약 30 s(1분당 0.3 s) 추정이다. encoder가 병목이면 wall 이득은 줄어든다: 측정 필요.; 근거 유형: 정적 추정)
- **무손실 근거**: sosfilt는 zi로 상태를 잇는 순차 재귀라 분할과 무관하게 표본이 같고, 에너지 부분합은 원래 경계별로 같은 numpy 합을 쓰며, clipping은 정수 논리이고 true-peak 블록은 push 크기와 무관하게 `_tp_block`으로 고정이다. resampler와 `_to_int16`은 원소별 연산이라 E0다. mp3 바이트가 WriteSample 크기와 무관한지는 테스트로 증명해야 한다.
- **잃을 수 있는 것**: sink writer에 큰 sample을 주면 mp3 바이트가 달라질 수 있다(다르면 WriteSample만 원래 크기로 되돌린다). gap 채움 전에 묶음을 flush해야 순서가 같다. `push_many`는 dsp.py 변경이다. clipping의 `_add_run` 호출 순서가 바뀌므로 최종 `merge_spans` 결과가 같음을 테스트로 고정해야 한다.
- **검증 방법**: mp4 fixture에서 임시 mp3의 sha256, Levels 전 필드, pcm이 현재 경로와 같은지 검사한다. 블록 수와 블록당 µs timer를 넣고 IS1009a mp4(12분)의 extract_mp3 wall을 A/B한다.
- **선행 기록**: R44 (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 인용한 호출 구조는 코드와 일치한다: ReadSample당 블록 하나, 블록당 `_vcall` 6회(매번 cast와 proto 객체 생성), rate가 같으면 `rs.push`가 블록마다 `[x.copy()]`를 내어 `_to_int16`과 `_write_sample`도 AAC frame마다 돈다. 다만 블록 크기(1,024 frame)와 단가는 미측정이고 R44에는 mp4 ingest의 분해가 없다. sosfilt(zi로 잇는 순차 재귀), 행별 채널 합, `_tp_block` 고정 true peak는 분할과 무관하다. 필요한 guard: (1) `_loudness`의 부분합은 원래 경계별로 유지한다(pairwise 합이 분할에 의존). (2) clipping은 `_add_run` 순서가 바뀌는데, frame 기준 병합이 `merge_spans`의 초 기준 병합의 부분집합이라 최종 span은 같아야 하나 test로 고정하거나 원래 순서(run의 끝이 속한 블록, 채널, 시작)로 emit한다. (3) raw를 join하기 전에 sample마다 `len // n * n`으로 자른다(지금은 sample별로 부분 frame을 버린다). (4) `_vcall` cache의 key는 vtable 주소가 아니라 함수 주소로 한다(MFShutdown 뒤 DLL이 다시 올라가면 낡은 pointer로 프로세스가 죽을 수 있다). (5) 임시 mp3의 sha256이 같지 않으면 WriteSample만 원래 크기로 둔다(resample 경로는 이미 10 s 단위로 쓰므로 큰 sample 자체는 동작한다). (6) gap, EOS, 형식 변화 앞에서 flush하고 `decode()`의 skip 뒤 경계를 맞춘다. 먼저 블록 수와 extract_mp3의 구간별 시간을 IS1009a mp4에서 잰다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 없을 것으로 예상(테스트 필요). 독립 추정: 48 kHz 100분 = 288M frame / 1,024 = 281,250 block이다. 코드에서 센 블록당 Python 비용(추정 단가): reader 약 35 µs(`_vcall` 6회 + `_Com` 2개 + string_at + frombuffer), meter.push 약 85 µs(sosfilt wrapper 30-50, bool_runs 2회 약 25, 나머지 약 10), rs.push + `_to_int16` 약 10 µs, `_write_sample` 약 45 µs(COM 호출 11회)로 합 약 175 µs x 281k = 약 49 s다. 묶으면 meter / int16 / write의 140 µs x (281,250 - 8,789) = 약 38 s가 빠지고 경계별 회계 약 7 µs x 281k = 약 2 s와 join memcpy 약 0.3 s가 더해져 주 스레드 CPU 약 35 s 절감이다. reader의 약 10 s는 ReadSample이 frame마다 필요해 남는다. wall은 MF의 MP3 encoder thread가 병목이면 그만큼 줄어 100분 영상당 0-35 s, 현실적으로 10-30 s로 본다(단가 전부 미측정). quick suite는 0이다. meter 쪽은 코드로 확인했다: 에너지 합(dsp.py:715, 718)과 `_frames_to_steps`의 reshape-sum(447)은 연속 slice의 index 기준 합이라 원래 경계를 유지하면 같고, true peak은 `_tp_block` 고정이다(680, 729). clipping은 `_add_run` 순서가 바뀌지만 frame 규칙(gap = round(0.05 x sr), 764)이 `merge_spans`의 '< 0.05 s' 규칙(1180, 정렬 후 병합)에 0.5 / sr 이상의 여유로 포함되므로 최종 span과 `_clipped`는 순서와 무관하다: 그래도 테스트로 고정한다. 가장 큰 위험은 WriteSample 크기다: mp3 byte가 sample 크기와 무관하다는 근거가 없고, 다르면 영상 입력의 모든 하류 출력이 바뀌는 E3이므로 sha256이 같을 때만 묶고 아니면 원래 크기로 둔다(이득 중 약 45 µs x 272k = 약 12 s 포기). `_vcall` cache는 이득이 1-2 s뿐인데 낡은 pointer는 프로세스를 죽이므로 빼거나 매 호출 vtable에서 읽은 함수 주소를 key로 한다. 그 밖의 guard: sample별 `len // n * n` 절단(winmf.py:492)을 join 전에 하고, gap의 zero block, EOS, 형식 변화 앞에서 flush하며, frame 크기를 1,024로 가정하지 않는다(HE-AAC 2,048, mp3 1,152). 채택된 최적화와의 충돌은 없고 MED-01의 선행 조건이며, tests에는 extract_mp3 / LevelMeter 관련 검사가 거의 없어(test_media.py에 1건) pcm, Levels 전 필드, mp3 sha256의 동등성 테스트를 새로 만들어야 한다.

#### LME-11 · 스테레오 downmix의 중복 전체 길이 사본 2개를 없앤다
- **등급**: 영향 B · 정확성 E1 · 공수 XS · 우선순위 P1 · 분류 memory-ram · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/media.py:466 (concatenate: src/audioanalizer/media.py:247-249; pcm lifetime: src/audioanalizer/pipeline/stages/ingest.py:67-76)`
- **현재 동작**: `mono = ((left + right) * np.float32(0.5)).astype(np.float32)`는 합, 곱, `astype`의 기본 복사로 전체 길이 float32 배열을 3개 만든다. 곱의 결과가 이미 float32이므로 마지막 사본은 값이 같은 중복이다. 그동안 `pcm`((n, 2), ingest.py:76에서야 del)도 살아 있다. `decode`의 `np.concatenate(pieces)`도 조각과 결과가 순간 2배다. ingest는 prefetch가 시작되기 전의 유일한 스테이지라 전부 주 경로다.
- **제안**: `mono = left + right; mono *= np.float32(0.5)`로 바꾼다(배열 1개, 제자리 곱). `decode`의 concatenate 2배는 probe의 길이로 미리 할당하고 모자라면 늘리는 방식으로 줄일 수 있으나 별도 단계로 둔다.
- **기대 효과**: 스테레오 입력에서만 전체 길이 pass 2회와 할당 2회가 줄어 100분에 약 0.1-0.3 s다(정적 추정). 동시에 사는 임시 배열은 최대 2개라 순간 사용은 배열 1개분(분당 3.84 MB: 5분 -19 MB, 100분 -384 MB)만 줄고, mono 입력과 측정되는 프로세스 peak RAM에는 0이다. (분석가 원추정: 스테레오 입력에서 전체 길이 float32 임시 배열 2개가 준다(분당 7.68 MB: 5분 -38 MB, 100분 -768 MB의 순간 사용). 전체 길이 패스 2회도 준다(100분에 0.1-0.3 s 수준, 측정 필요). 모노 입력에는 변화가 없다.; 근거 유형: 정적 추정)
- **무손실 근거**: 원소마다 같은 float32 덧셈과 같은 float32 곱셈이 같은 순서로 실행된다. 제자리 연산은 저장 위치만 다르다. array_equal 테스트로 확인한다.
- **잃을 수 있는 것**: 없음에 가깝다. `left + right`는 새 배열이라 `pcm`을 건드리지 않는다. quick suite의 입력이 모노이면 그 항목들에는 이득이 없다.
- **검증 방법**: 무작위 스테레오 float32에서 구/신 `downmix(...).mono`를 `np.array_equal`로 비교한다(tests/test_speed_equivalence.py). 긴 스테레오 파일에서 ingest 구간의 RSS 피크를 본다.
- **선행 기록**: 없음 (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. media.py:466의 할당 3회와 ingest.py:76까지의 pcm 수명, ingest가 prefetch 전의 주 경로라는 점(runner.py:290-292)은 맞다. 그러나 -768 MB는 틀렸다: 세 배열 중 동시에 사는 것은 2개뿐이라 1개분만 줄고, ingest 구간의 최고점은 decode의 np.concatenate(pieces + 결과 = mono 4개분)가 그대로 정하므로 MED-03 없이는 그 구간의 피크도 변하지 않는다. 손실 시나리오: 입력이 float64(tests/test_media.py:104-126의 np.stack 입력)이면 제자리 곱의 결과가 float64로 남고 정수 입력이면 예외가 난다. guard는 `mono = left + right; mono *= np.float32(0.5)` 뒤의 `astype(np.float32, copy=False)`(또는 float32일 때만 새 경로)이고, float32와 float64 무작위 스테레오에서 값과 dtype을 np.array_equal로 비교하는 테스트를 둔다. Windows의 numpy에 temporary elision이 없다는 전제는 .venv를 볼 수 없어 확인 불가다. 같은 변경이 MED-04(media.py:466)에 있고 concatenate 부분은 MED-03이므로 병합할 때 하나로 묶는다.
- **동일 제안(병합됨)**: MED-04

#### MED-06 · sha256_of를 decode와 겹치는 스레드로 옮기고 hashlib.file_digest로 교체
- **등급**: 영향 B · 정확성 E0 · 공수 XS · 우선순위 P1 · 분류 concurrency · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/media.py:470-475; src/audioanalizer/pipeline/stages/ingest.py:92`
- **현재 동작**: ingest의 마지막에 원본 파일을 1 MB씩 다시 읽어 직렬로 해시한다(`f.read(1 << 20)`이 매번 새 bytes를 할당). 스트리밍이라 메모리는 일정하다. 1 GB 영상은 SHA-256 0.4-2 GB/s 기준 0.5-2.5 s, 240 MB mp3는 0.1-0.6 s다.
- **제안**: Ingest 시작 시(probe 성공 뒤) 스레드에서 `hashlib.file_digest(f, "sha256")`(Python 3.11+, readinto와 재사용 buffer, GIL 해제)을 시작하고 InputInfo를 만들기 직전에 join한다. 스레드의 예외는 join 때 다시 던진다.
- **기대 효과**: 해시 시간 전체가 decode 뒤로 숨는다: 약 10 MB 입력(quick meeting으로 가정) 0.01-0.04 s, 100분 mp3(100-240 MB) 0.1-0.6 s, 1 GB 영상 0.5-2.5 s(SHA 확장이 없고 throttling된 CPU면 최대 약 4 s)다. hashlib.file_digest로의 교체 자체는 해시 시간의 수 % 이하다. (분석가 원추정: 1 GB 영상 0.5-2.5 s, 100분 mp3 0.1-0.6 s, quick meeting(약 10 MB) 0.01-0.02 s가 decode 뒤로 숨는다. MSI CPU의 SHA 확장 유무에 따라 다르다: 측정 필요.; 근거 유형: 정적 추정)
- **무손실 근거**: 같은 바이트의 같은 digest다.
- **잃을 수 있는 것**: HDD에서는 디코더와 해시가 같은 파일을 두 위치에서 읽어 seek가 늘 수 있다(NVMe는 무관). decode가 실패하면 스레드를 finally에서 join해야 한다.
- **검증 방법**: 기존 test_media의 `info.sha256 == media.sha256_of(...)` 검사를 유지한다. 1 GB mp4에서 ingest timer를 A/B한다.
- **선행 기록**: 없음 (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 코드 사실은 모두 맞고 ingest는 prefetch 전이라 겹칠 다른 thread가 없다(runner.py:290-292); registry에는 R44의 측정만 있다. guard: (1) 수 MB 미만의 파일은 지금처럼 inline으로 해시한다(thread 생성 비용이 해시보다 큰 3초 clip에서 느려지지 않게). (2) decode가 실패하면 중단 flag로 thread를 멈추고 finally에서 join해 decode의 예외를 먼저 던진다: file_digest 한 번 호출은 중단할 수 없으므로 readinto loop가 낫고, Windows에서 열린 handle이 남으면 호출자가 파일을 지우거나 옮기지 못한다. (3) 해시 handle이 열린 채 Media Foundation과 miniaudio가 같은 파일을 여는 공유 모드를 실제 mp4로 시험한다(지금은 직렬이라 한 번도 겹친 적이 없다). HDD 우려는 해시가 디코더보다 훨씬 빨라 앞서 읽고 디코더는 page cache에서 받으므로 작다고 보지만 측정은 없다. 같은 변경이 LCP-10과 LME-12에 있다; 먼저 1 GB mp4와 100분 mp3의 ingest timer를 A/B한다.
- **동일 제안(병합됨)**: LCP-10, LME-12

#### MED-07 · LevelMeter의 true peak와 loudness + clipping을 서로 다른 소비자로 분리
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 concurrency · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/dsp.py:669-682; src/audioanalizer/dsp.py:727-739; src/audioanalizer/media.py:243-244; src/audioanalizer/media.py:414-415`
- **현재 동작**: `push`가 `_loudness`, `_clipping`, `_true_peak`를 차례로 실행한다. laptop profile 60분(16 kHz mono): push 3.78 s 중 `_true_peak` 2.58 s(1,800회), `_loudness` 0.62 s, `_clipping` 0.41 s다. true peak는 2 s 블록마다 `resample_poly(seg, 4, 1)`을 부른다.
- **제안**: true-peak 상태(`_tp_*`, `_peak`)와 loudness / clipping 상태는 서로 읽지 않으므로 같은 블록 순서를 받는 두 스레드로 나눈다(MED-01의 큐 하나 추가). 대안으로 `_true_peak` 블록들을 `dsp.run_blocks`로 병렬 실행하고 블록별 최댓값의 max를 취한다.
- **기대 효과**: profile의 2.58 s는 모든 2 s block을 resample한 합성 음성 값이고, 실제 녹음은 dsp.py:732의 skip으로 더 적게 든다. 16 kHz 5분은 0.05 s 이하다(MSI ingest 전체가 0.16-0.24 s, critical path 밖). 48 kHz stereo 100분에서만 min(true peak, loudness + clipping) = 약 2-8 s(추정)가 준다. (분석가 원추정: meter wall이 max(true peak, loudness + clipping)가 된다: profile 비율로 16 kHz 5분 약 0.31 -> 0.21 s, 48 kHz stereo 100분 최대 31 -> 21 s다. dsp 단위와 겹치는 항목이다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 두 소비자 분리는 같은 연산을 같은 순서로 한다. 블록 병렬 대안은 skip 조건이 최적화일 뿐이고 최종 값이 블록별 최댓값의 max라서 순서와 무관하다(E1, 테스트 필요).
- **잃을 수 있는 것**: 블록 병렬 대안은 skip이 줄어 총 CPU가 늘 수 있다. 스레드는 4개 이하로 둔다(R136).
- **검증 방법**: Levels 전 필드를 직렬 경로와 비교한다. ingest timer를 16 kHz 5분 wav와 48 kHz stereo 60분 mp3에서 A/B한다.
- **선행 기록**: R136 (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. push의 순서와 두 상태 묶음의 독립성은 코드로 확인된다(`_frames`는 `_clipping`만 읽는다). 빠진 사실은 `_true_peak`가 732행의 조건이 참일 때만 resample한다는 점이고, profile의 1,800회는 수준이 고른 합성 음성이라 전부 resample된 경우다. 손실 시나리오: pyannote import가 GIL을 쥔 동안 queue 전달마다 재획득 대기(최대 5 ms)가 붙어 짧은 파일의 ingest가 느려질 수 있다. 길이 x rate x 채널이 큰 입력에서만 thread를 쓰고 quick 항목의 ingest를 실행 안에서 잰다. block 병렬 대안은 채택하지 않는다: skip을 잃어 실제 녹음에서 총 CPU가 몇 배 늘고, bound가 반올림 수준에서 빗나가면 peak가 달라질 수 있다. queue 길이를 제한하고 consumer의 예외를 `result()`에서 다시 던지며 Levels 전 필드를 mono / stereo / 짧은 block / 빈 입력으로 시험한다. `resample_poly`와 `sosfilt`가 GIL을 놓는지는 여기서 확인 불가라서 48 kHz stereo 60분의 meter 단독 A/B가 먼저다. MED-01에 의존한다.

#### MED-08 · mp3 전체 frame scan이 중복: probe와 _open_miniaudio가 각각 실행하고, 영상 경로의 probe(dst)는 쓰지 않는 duration을 위해 실행
- **등급**: 영향 B · 정확성 E1 · 공수 S · 우선순위 P1 · 분류 redundant-work · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/media.py:157-162,283-286,426; src/audioanalizer/pipeline/stages/ingest.py:55-64; src/audioanalizer/mediainfo.py:351-393`
- **현재 동작**: `mp3_get_file_info`는 frame 수를 세느라 파일 전체를 읽는다. mp3 입력은 probe에서 1회, `_open_miniaudio`에서 sr과 채널 수만 얻으려고 1회 더 돈다. 영상 경로는 임시 mp3(100분 240 MB)에 대해 `probe(dst)`와 decode에서 2회 돌고, ingest는 `written`의 bit_rate / sample_rate_hz / channels만 쓴다(duration 미사용).
- **제안**: `_probe_miniaudio`가 성공하면 (sr, 채널)을 MediaProbe의 비공개 필드에 담고, `decode(..., native=(sr, ch))`로 넘겨 `_open_miniaudio`가 info 호출 없이 `stream_file`을 연다. extract_mp3는 `probe(dst)` 대신 첫 frame header(`_mpeg_audio_header`의 sample_rate, mono)와 `mp3_bitrate`로 AudioStream을 만든다(duration_sec은 None).
- **기대 효과**: scan 1회는 240 MB를 page cache에서 읽고 frame header 약 25만 개를 넘기는 일이라 0.1-0.3 s로 추정한다(미측정). 100분 mp3 입력은 1회(0.1-0.3 s), 100분 영상은 2회(0.2-0.6 s)가 줄고, wav / flac인 quick suite는 0이다. (분석가 원추정: scan 1회는 page cache에서 240 MB당 약 0.05-0.15 s로 추정한다. 영상 100분 0.1-0.3 s, mp3 입력 100분 0.05-0.15 s 절감이다. 측정 필요.; 근거 유형: 정적 추정)
- **무손실 근거**: probe가 성공한 파일에만 값을 넘기므로 miniaudio / MF 선택이 지금과 같고, sr과 채널은 같은 첫 frame에서 나온다.
- **잃을 수 있는 것**: extract_mp3가 돌려주는 AudioStream의 duration_sec이 None이 된다(ingest는 쓰지 않으나 다른 호출자가 생기면 영향). MPEG-1 Layer III CBR이 아닌 mp3에서는 header 추정이 다를 수 있어 우리 encoder 출력에만 적용한다.
- **검증 방법**: fixture mp4에서 새 AudioStream의 bit_rate / sample_rate_hz / channels가 `probe(dst).audio`와 같은지, decode 결과가 `array_equal`인지 검사한다.
- **선행 기록**: R44 (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 코드 사실은 맞다: mp3는 probe(157-162)와 _open_miniaudio(283-286)에서 info를 두 번 부르고, extract_mp3의 probe(dst)(426)가 낸 값 중 ingest는 bit_rate / sample_rate_hz / channels만 쓴다(59-64). mp3_get_file_info가 파일 전체를 읽는다는 것은 .venv를 볼 수 없어 dr_mp3의 동작에 대한 기억에 근거한 가정이다. probe가 얻은 (sr, ch)를 넘기는 부분은 E0이다. header로 AudioStream을 만드는 부분은 E1이며, mono / stereo x 32 / 44.1 / 48 kHz fixture에서 probe(dst).audio와 세 필드가 같은지 검사해야 한다. miniaudio가 임시 mp3를 거부해 MF로 넘어가는 경로에서는 bit_rate의 출처가 달라질 수 있으므로 그때는 지금의 probe(dst)로 돌아가야 한다. extract_mp3의 호출자는 ingest 하나뿐이라 duration_sec이 None이 되어도 지금은 영향이 없다.

#### VAD-01 · rescan 구간을 한 번에 넘겨 front를 구간 경계 너머로 미리 돌리고 구간별 LSTM을 worker에 분산
- **등급**: 영향 B · 정확성 E1 · 공수 M · 우선순위 P2 · 분류 concurrency · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/vad.py:194-210; src/audioanalizer/_silero_batch.py:129-155`
- **현재 동작**: `_rescan_gaps`는 구간마다 `_silero_spans(wav[a:b], ...)`를 직렬로 부른다(vad.py:207-209). 구간이 512창(16.4 s) 미만이면 `if a + block < n`(_silero_batch.py:142)이 성립하지 않아 메인 스레드가 front를 `p.result()`로 기다리기만 한다. 128창(4.1 s) 미만이면 `step = -(-m // max(1, min(workers, m // MIN_ROWS)))`(154행)가 future 1개만 만든다. R48의 창당 비용(front 87.7 µs, LSTM 40.7 µs)으로 구간 길이별 창당 128 µs(2-4 s), 85 µs(4-6 s), 70 µs(6-8 s), 63 µs(8-16 s)이고 1차 pass는 45 µs다. rescan은 발화 세트에서 VAD의 26-33 %였다(R50, new7: 1.42-2.25 s / 5.42-6.90 s).
- **제안**: `SileroBatch.probs_many(wavs)`를 추가하고 `_rescan_gaps`가 대상 구간을 모두 모아 한 번 부른다. 방식 A: 모든 구간의 frame slice를 구간 순서대로 pool에 제출하되 대기 중인 창 수를 2·BLOCK 이하로 유지해 front를 구간 경계 너머로 미리 돌리고, 메인 스레드는 구간마다 h, c를 0으로 새로 두고 `_steps`, `_decode`를 순서대로 돈다. 방식 B(추가): 1024창 미만 구간은 구간 하나를 pool task 하나로 돌린다(그 스레드에서 `inference_mode` 진입, front를 128창씩 inline, 이어서 `_steps`, `_decode`; task 안에서는 pool에 submit하지 않는다). 긴 구간은 기존 `probs` 경로를 쓴다. 결과는 구간 index 순으로 모아 지금처럼 `from_probs`에 넘긴다.
- **기대 효과**: 창당 비용의 재계산은 맞다(front 87.7 µs, LSTM 40.7 µs; 구간 길이별 128 / 85 / 70 / 63 µs, 1차 pass 45 µs). rescan 5,000-7,900창이면 지금 0.31-1.0 s, 방식 A로 약 0.2-0.36 s라 명목 0.1-0.65 s이나, pool dispatch 비용과 run_asr에서 VAD가 모델 preload와 겹치는 점(R53)을 빼면 발화 세트당 0.1-0.4 s 수준이고, quick meeting은 VAD가 critical path 밖이라(R48, R54) 0에 가깝다. (분석가 원추정: rescan 창당 63-128 µs → 방식 A 약 41-45 µs, 방식 B 약 32 µs((87.7+40.7)/4). R50의 rescan 창 수 5,000-7,900(1.42-2.25 s ÷ 0.284 ms)에 대해 0.31-1.0 s → 0.16-0.36 s, 발화 세트당 약 0.1-0.7 s 절감 추정이다. 실제 구간 수와 길이 분포는 측정 필요다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 창마다 같은 kernel이 같은 576개 값에 돌고, 구간마다 LSTM이 0 상태에서 같은 순서로 재귀한다. 바뀌는 것은 scheduling과 slice 구성뿐이며, slice와 block 구성에 값이 무관함은 tests/test_vad.py:404, 407-424가 이미 보인다.
- **잃을 수 있는 것**: 방식 B에서 `_steps`를 여러 스레드가 동시에 부른다: TorchScript 함수의 스레드 안전성에 의존한다(첫 실행은 자기 검사에서 끝난다). pool task 안에서 pool future를 기다리면 교착이므로 front는 inline이어야 한다. 동시에 도는 front 중간값은 4×2.5 MB로 지금(block당 약 10 MB)과 같은 수준이다. 긴 단일 구간을 task 하나로 돌리면 느려지므로 길이 분기가 필요하다.
- **검증 방법**: equivalence test: 창 수 63, 127, 128, 511, 513, 2000의 구간 목록에서 `probs_many`의 각 결과가 `probs(w)`와 `torch.equal`(worker 1-4), `silero_regions`의 span 목록이 현재 구현과 동일함을 확인한다. timer: `_rescan_gaps` wall을 fleurs_ja, ls_other와 257,832창 corpus에서 잰다.
- **선행 기록**: R48, R50, R54 (구간 간 병렬화와 구간 경계 너머의 lookahead는 기록에 없다) (검증: 일부 선행)
- **검증 판정**: 사실 확인 · 이득 과대 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 142행과 154행의 동작, MIN_ROWS 64, BLOCK 512는 서술대로이고 slice와 block 독립성은 tests/test_vad.py:404, 407-424가 보인다. 방식 A는 LSTM이 main 스레드에서 구간 순서대로 0 상태부터 돌아 scheduling만 바뀌므로 먼저 넣을 수 있다. 방식 B는 scripted `_steps`를 4개 스레드가 동시에 부르고, 1차 pass가 512창 이하인 파일에서는 TorchScript의 profiling 실행에서 최적화 plan으로의 전환이 worker 안에서 동시에 일어날 수 있어 별도 test(구간 수 x worker 1-4 x 반복) 없이는 넣으면 안 된다. guard는 `probs_many`가 기존 분기(512표본 미만, 8 kHz, `batched()`가 None, `from_probs` 없음)를 그대로 지키고 결과를 구간 index 순으로 모으는 것이다. 먼저 pyannote import 스레드가 도는 상태에서 `_rescan_gaps`의 wall과 구간 길이 분포를 재야 한다: batched 경로는 GIL이 바쁜 스레드 옆에서 더 느려진다(R54: 1.13 -> 1.47 s).

#### VAD-02 · block과 slice당 Python 수준 torch 호출을 1-2개로 묶어 GIL 재획득 대기를 줄임
- **등급**: 영향 B · 정확성 E1 · 공수 M · 우선순위 P2 · 분류 concurrency · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/_silero_batch.py:84-90; src/audioanalizer/_silero_batch.py:139-146; src/audioanalizer/_silero_batch.py:157-178`
- **현재 동작**: block마다 메인 스레드가 `torch.cat(parts)`, `_steps`, `_decode`의 9개 연산(relu, index, conv, empty, 대입, slice, sigmoid, reshape 2회) 등 Python 수준 torch 호출 약 12-16개를 하고, worker는 slice마다 `_front`에서 약 20개를 한다. 호출마다 GIL을 놓았다 다시 잡는다. GIL을 쥔 스레드 옆에서 batched 경로는 1.13 → 1.47 s(+30 %)인데 호출 하나인 `audio_forward`는 2.49 → 2.58 s(+4 %)였다(R47, R54). 실행에서는 VAD 내내 pyannote import 스레드가 GIL을 쥔다.
- **제안**: (a) `_steps`가 `parts: List[Tensor]`를 받아 안에서 `torch.cat`한다. (b) `_decode`는 block마다가 아니라 모아 둔 `hs`에 대해 파일당 1회(또는 64 block마다 1회, 16 MB) 부른다. (c) `_front`의 본문(pad, `thnn_conv2d`, 제곱합, sqrt, conv+ReLU 4단)을 `torch.jit.script` 함수 하나로 옮겨 slice 하나가 GIL 없는 호출 하나가 되게 한다. 연산과 순서는 그대로다.
- **기대 효과**: 경합 아래 VAD stage 시간의 상한은 약 0.45 s로, analyst의 0.25 s보다 크다(meeting: GIL-busy thread 옆 0.86 s, 실행 안 0.896 s 대 단독 4 worker 약 0.41 s = 1.31 s x 9,171 / 28,974). quick 항목의 wall은 R48 선례대로 0에 가깝다. VAD가 front의 critical path가 되는 긴 파일에서만 import가 GIL을 쥔 동안의 손실(최대 수 초, 추정)이 회수된다. (분석가 원추정: GIL 경합 아래에서 block당 재획득 대기(최대 5 ms씩)가 준다: R47의 경합 손실 0.34 s / 9,171창 중 `audio_forward` 수준(0.09 s)을 넘는 약 0.25 s가 상한이다. 경합이 없으면 0에 가깝다. meeting에서는 VAD가 critical path 밖이라 wall 이득은 측정 필요다.; 근거 유형: 측정 필요)
- **무손실 근거**: 같은 ATen 연산이 같은 입력에 같은 순서로 돈다. `_decode`의 값이 block 구성과 무관함은 tests/test_vad.py:404, 423이 보인다. TorchScript의 최적화 pass가 연산을 바꾸지 않는지는 `torch.equal`로 증명해야 한다.
- **잃을 수 있는 것**: TorchScript 안에서 `torch.ops.aten.thnn_conv2d`가 풀리는지, CPU fusion이 strided sigmoid를 벡터 경로로 바꾸지 않는지는 미확인이다(→ (b)에서 sigmoid는 Python에 둘 수 있다). `hs`를 모으면 16 KB/초의 일시 메모리가 생기므로 64 block 단위로 끊는다. 불일치 시 `batched()`의 검사가 원래 경로로 돌린다.
- **검증 방법**: tests/test_vad.py:391-424를 그대로 통과시키고 257,832창 corpus에서 0개 차이를 확인한다(opt-vad-batch 방식). timer: GIL을 쥔 Python 스레드 옆과 단독에서 `probs` wall, 실행 안의 vad stage 시간(meeting, fleurs_ja)을 잰다.
- **선행 기록**: R47, R48, R54 (경합 손실은 기록되었으나 원인과 대책은 없다); R37 (전역 switch interval 1 ms 기각: 여기서는 전역 설정을 건드리지 않는다) (검증: 일부 선행)
- **검증 판정**: 사실 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 호출 수(`_decode` 9개, `_front` 약 20개)와 R47의 수치는 코드, registry와 맞다. wall 이득은 긴 파일과 utterance set에서만 기대할 수 있고 측정 전에는 확인 불가다. (a)와 (b)는 연산과 입력이 그대로라 안전하다. (b)의 64 block(32,768창) 묶음은 시험된 8,192창을 넘으므로 `torch.equal` test를 더하고, 일시 메모리 약 +17 MB를 감수한다. (c)는 `torch.ops.aten.thnn_conv2d`의 script 해석, profiling executor의 첫 호출 비용(R46)과 최적화 pass, 4 worker의 동시 첫 실행이 미확인이다. 257,832창 0개 차이와 timer 이득이 모두 확인될 때만 넣고 `inference_mode`는 Python wrapper에 남긴다. 측정 순서는 GIL-busy thread 옆의 `probs` wall, 실행 안의 vad stage, 20분 이상 파일의 front다.

#### VAD-04 · 긴 mono 파일: decode block이 들어오는 대로 1차 pass를 진행(ingest와 겹침)
- **등급**: 영향 B · 정확성 E1 · 공수 L · 우선순위 P2 · 분류 architecture · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/ingest.py:67-83; src/audioanalizer/media.py:231-249,332-370; src/audioanalizer/_silero_batch.py:129-146; src/audioanalizer/pipeline/runner.py:41,258,290-292`
- **현재 동작**: `media.decode`가 pcm 전체를 돌려준 뒤(ingest.py:67-71) downmix와 `ctx.audio` 설정이 끝나야 VAD가 시작한다. decode는 내부에서 block 단위다(`_open_audio`, `StreamResampler`, media.py:233-269). 1차 pass는 파일 시작부터의 고정 격자와 순차 상태만 쓰는 인과적 계산이고 LSTM에 묶여 오디오 1분당 약 84 ms(100분 약 8.4 s)다.
- **제안**: probe의 길이가 기준(예: 20분) 이상이고 source가 1채널이며 video 추출이 아닐 때만, ingest 시작 시 스레드에서 torch와 silero를 로드하고 `media.decode`에 block callback을 넘긴다. consumer는 누적 표본이 BLOCK창을 채울 때마다 front를 pool에 제출하고 자기 스레드에서 `_steps`, `_decode`를 순서대로 돌며, decode가 끝나면 마지막 부분 창을 처리해 확률 전체를 `ctx.extras`에 둔다. Vad stage는 표본 수가 `ctx.audio`와 맞는 확률이 있으면 `from_probs`와 rescan만 하고, 아니면 지금 경로로 간다.
- **기대 효과**: 1차 pass 창당 45 µs(257,832창 11.6 s)에서 100분 약 8.4 s는 맞지만, 절감은 min(decode 시간 - silero 로드와 자기 검사, 8.4 s)이고 ingest 뒤 main 경로(vad + audio_quality + 앞당긴 language_id)가 pyannote import/load 대기(약 8-12 s)보다 길 때만 wall로 남는다. 16 kHz mono wav는 decode가 짧아 그만큼만 겹치고, 긴 압축 파일의 decode 시간은 기록에 없어(R44, R152) 확인 불가다. (분석가 원추정: decode가 1차 pass보다 길면 100분 파일에서 최대 약 8.4 s(분당 84 ms)다. 5분 파일은 대상이 아니다. 긴 압축 파일의 decode 시간과 GIL 경합은 측정 필요다.; 근거 유형: 측정 필요)
- **무손실 근거**: 같은 표본, 같은 격자, 같은 상태 순서다. 확률이 block 구성과 무관함은 tests/test_vad.py:404, 423이 보인다. mono에서 downmix가 표본을 그대로 넘긴다는 전제는 test로 확인해야 한다.
- **잃을 수 있는 것**: stereo는 downmix 결정이 파일 전체에 의존하므로 제외해야 한다. video 경로는 끝을 자른다(ingest.py:72-74). torch import를 ingest 옆 스레드로 옮기는 것은 짧은 파일에서 R9, R10이 기각한 형태이므로 길이 gate가 필수다. ingest의 Python block 반복이 GIL 경합으로 느려질 수 있다. 구조가 복잡해진다.
- **검증 방법**: test: consumer에 임의 크기의 block으로 나눠 넣은 확률이 `probs(wav)`와 `torch.equal`임을 확인한다. A/B: 60분, 100분 mono mp3의 ingest + vad wall, 짧은 파일과 stereo에서 경로가 꺼져 시간과 출력이 같음을 확인한다.
- **선행 기록**: R9, R10, R6 (import를 옆 스레드로: 짧은 파일에서 기각; 여기서는 긴 파일의 decode 구간에 한정한다), R152 (긴 파일 A/B 없음) (검증: 기각 이력 있으나 새 각도)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 코드 사실은 맞다: mono는 decode가 channels=1로 돌고 downmix가 표본을 그대로 넘기며(media.py:447-448), block 구성 독립성은 tests/test_vad.py:404, 423이 보인다. 다만 runner.py:41의 `import torch`가 ingest 전의 `_resolve_device`(runner.py:258) 안에 있어(함수 머리는 미확인, 추정) device 자동 판정 실행에서는 torch가 이미 올라와 있고, 옆 스레드로 옮겨지는 것은 silero import, load, `batched()` 자기 검사뿐이라 R9, R10의 기각 사유는 약하게만 적용된다. 손실 시나리오: (1) consumer의 예외가 ingest를 죽이면 STAGE_FAILED 격리가 깨지므로(ingest는 try 밖이다) 삼키고 Vad stage가 지금 경로로 다시 계산해야 한다; (2) decode 실패, 길이 불일치, energy backend, video 추출, stereo, 사용자 지정 stage 목록에서는 경로가 꺼져야 한다; (3) 코어가 적은 CPU-only 기기에서 decode + LevelMeter + front worker 4개가 겹쳐 ingest가 느려질 수 있다. guard는 길이와 형식 gate, 표본 수 일치 검사, 임의 block 분할에서 `torch.equal` test다. 가장 강한 반론은 effort L에 비해 VAD가 critical path에 있는지조차 긴 파일에서 측정된 적이 없다는 점이므로, 먼저 60분과 100분 mono mp3의 ingest, vad, pyannote 대기 timer를 재야 한다.

### 6.3.4 채택 후보 (영향 C: 미세 최적화 · 코드 건강)

#### MED-09 · 영상 한 개에 MF probe 2회, source reader 3회, MFStartup / MFShutdown 4회
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/media.py:186,265-268,406,422; src/audioanalizer/winmf.py:247-263,330-331,398-402,556`
- **내용**: `_open_audio`는 audio_index를 MF stream index로 바꾸려고 `winmf.probe`를 다시 실행한다(media.py:265). 호출자가 가진 `AudioStream.index`가 이미 그 값이다(media.py:193). probe, 재probe, AudioReader, write_audio가 각각 `_session()`으로 MFStartup / MFShutdown을 반복한다. → `_open_audio(path, audio_index, channels, mf_index=None)`에 `stream.index`를 넘겨 재probe를 건너뛴다. Ingest가 MF를 쓸 입력에서는 바깥에 `_session()` 하나를 열어 안쪽 MFStartup이 참조 수만 늘리게 한다.
- **효과와 무손실 근거**: 없어지는 것은 MF 입력 하나당 source reader 생성 1회와 MFStartup / MFShutdown 1-3회로 0.02-0.15 s로 추정한다(미측정; 길이와 거의 무관하고 moov 크기에 따른다). quick suite는 0이다. (측정 필요) / 디코딩에 쓰는 COM 호출과 그 순서가 같고 같은 stream index를 고른다.
- **검증 판정**: 사실 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 횟수는 맞다: probe(186), 재probe(265), AudioReader(268), write_audio(556)로 세션 4회, source reader 3회다. mf_index 전달은 같은 파일의 같은 probe 결과라 E0이지만, probe가 _probe_mf를 거친 경우에만 넘겨야 한다(miniaudio probe 뒤 MF로 넘어가는 경로의 index 0은 MF index라는 보장이 없다). 바깥 세션은 임시 폴더 정리까지 감싸면 MF가 mp3 handle을 늦게 놓을 때 삭제 실패가 ignore_cleanup_errors에 묻혀 임시 파일이 남을 수 있다: 범위를 extract_mp3 안으로 좁히고 ingest 뒤 임시 폴더가 없는지 테스트해야 한다. stream 범위 오류의 메시지가 달라지는 점도 테스트로 고정한다. 이득이 작아 mf_index 부분만 먼저 넣고 바깥 세션은 측정 뒤에 정하는 것이 맞다.

#### MED-12 · rate가 같을 때 StreamResampler.push가 모든 블록을 한 번 더 복사
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 memory-ram · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/media.py:336-339`
- **내용**: `up == down`이면 `return [x.copy()]`다. quick suite 전체(16 kHz)와 44.1 / 48 kHz 영상의 extract가 이 경로다. decode에서는 조각이 곧 concatenate로 다시 복사되고 extract에서는 `_to_int16`이 새 배열을 만든다. → `StreamResampler(..., copy=False)` 선택지를 두고 decode / extract_mp3에서만 쓴다. MED-03과 함께면 블록을 출력 배열에 바로 쓴다.
- **효과와 무손실 근거**: 100분 16 kHz mono는 384 MB memcpy 약 0.04-0.1 s, 48 kHz stereo 영상 extract는 2.3 GB 약 0.25-0.4 s, quick meeting은 약 5 ms다. RAM은 변하지 않는다(사본 대신 같은 크기의 원본 chunk가 남는다). (정적 추정) / 값은 같고 복사 한 번만 없어진다.
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. `return [x.copy()]`(339)와 그 뒤의 재복사(decode의 concatenate 247, extract의 _to_int16 433)를 확인했다. block이 재사용되지 않는다는 전제는 지금의 resample 경로가 이미 쓰고 있다(media.py:340이 view를 보관한다). MF block은 매번 새 bytes다(winmf.py:487-491). pyminiaudio가 chunk마다 새 array를 준다는 것은 .venv를 볼 수 없어 확인하지 못했으므로 테스트로 고정해야 한다. MF에서 온 view는 read-only지만 소비자 둘 다 새 배열을 만들어 밖으로 새지 않는다. 기본값은 copy=True로 두어야 하고, MED-03을 넣으면 decode 쪽은 이 변경이 필요 없어진다.

#### MED-13 · 같은 파일을 probe와 decode에서 7-8번 열고, 영상이 아니어도 임시 폴더를 만들며, mp3_bitrate는 Python으로 header를 탐색
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/media.py:135,144-145,255; src/audioanalizer/mediainfo.py:23-29,367-382; src/audioanalizer/pipeline/stages/ingest.py:51`
- **내용**: mp3 입력은 sniff, get_file_info, mp3_bitrate, id3_tags(probe), 다시 sniff, get_file_info, stream_file(decode), sha256으로 8번 열린다. `tempfile.TemporaryDirectory`는 영상이 아니어도 만들고 지운다. `mp3_bitrate`는 최대 32,768 위치에서 `_mpeg_audio_header`를 부르고 찾은 위치를 한 번 더 parse하며 `duration_sec` 인자는 쓰이지 않는다. → probe가 구한 family를 decode에 넘겨 sniff를 한 번만 한다. 임시 폴더는 `probe.has_video`일 때만 만든다. header 탐색은 `data.find(b"\xff", i)`로 후보만 검사하고 결과 객체를 재사용한다. 쓰지 않는 인자는 지운다.
- **효과와 무손실 근거**: open 2회와 mkdtemp / rmtree 1회로 실행당 약 1-5 ms이고, ingest는 pyannote import 옆이라 wall 이득은 0이다. header 탐색은 보통 ID3v2 바로 뒤 위치 0에서 끝나므로 최악의 경우(8-10 ms)만 준다. (정적 추정) / 같은 바이트에서 같은 값을 얻고 호출 횟수만 준다. find는 같은 첫 유효 위치를 찾는다.
- **검증 판정**: 사실 확인 · 이득 미미 · 손실 없을 것으로 예상(테스트 필요) · 판정 유지. mp3의 open 8회(sniff, get_file_info, mp3_bitrate, id3_tags, sniff, get_file_info, stream_file, sha256), 모든 입력의 TemporaryDirectory, 382행의 재parse가 확인된다. 쓰이지 않는 `duration_sec`도 맞다: media.py:162와 tests/test_media.py:256, 258 모두 넘기지 않는다. 이득은 측정 불가 수준이라 code health 항목이다. guard: `media.decode`는 bench/run_asr.py 등이 family 없이 부르므로 선택 인자(None이면 sniff)로 두고, 영상 경로의 임시 mp3에는 원본의 family를 넘기지 않는다. `find` 탐색은 지금의 범위 `i < min(len(data) - 4, 32768)`을 그대로 지켜야 같은 첫 위치가 나오므로 경계 fixture를 추가한다. get_file_info 중복을 다루는 MED-08과 같은 호출 경로를 고치므로 함께 구현한다.

#### MED-14 · mp4 태그 순회가 세 태그를 다 찾은 뒤에도 최상위 box 전부를 seek
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 io · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/mediainfo.py:171-206 (errors swallowed at src/audioanalizer/mediainfo.py:67-80)`
- **내용**: `_walk_mp4`는 파일 끝까지 모든 최상위 box를 `seek` + `read(8)`로 돈다. fragmented mp4(100분, 2 s fragment)는 moof / mdat 약 6,000개이고 seek마다 8 KB buffer를 다시 채운다. 찾은 뒤의 조기 종료가 없다. → title, artist, date가 모두 채워지면 즉시 반환한다(뒤의 항목은 `is None` 조건 때문에 어차피 무시된다). 파일은 `buffering=0`으로 열어 8 / 16 바이트만 읽는다.
- **효과와 무손실 근거**: title, artist, date가 모두 있는 fragmented mp4에서만 warm 기준 30-60 ms이고, 일반 mp4(top-level box 3-5개)와 태그가 일부만 있는 파일은 0이다. buffering=0은 seek와 read의 syscall 수가 같아 수 ms 이하다. (정적 추정) / 세 필드가 채워진 뒤에는 어떤 box도 결과를 바꾸지 못한다.
- **검증 판정**: 사실 부분 확인 · 이득 미미 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 조기 종료가 없고 `is None` 조건(204행) 때문에 뒤의 항목이 무시된다는 것은 맞다. 그러나 이득의 조건이 좁다: 세 태그가 모두 있어야 멈추는데 fragmented 녹화물은 대개 태그가 없어 지금과 같이 끝까지 돈다. E0 주장은 정확하지 않다: read_tags(67-80행)는 struct.error나 OSError가 나면 찾은 태그까지 버리고 빈 값을 돌려주므로, 뒤쪽이 손상된 파일(마지막 16바이트 안에 size == 1인 header, 읽기 오류)에서는 지금은 tags가 비고 조기 종료 뒤에는 찾은 값이 나온다(개선 방향이지만 출력 차이다). guard: 종료 조건은 세 필드가 모두 None이 아닐 때만으로 하고 재귀에서 돌아온 직후에도 검사한다; 정상 fixture의 tags 동일 테스트와 꼬리 손상 fixture의 동작을 명시하는 테스트를 둔다. 영상 한 개에 한 번(media.probe)만 불리므로 우선순위는 가장 낮다.

#### VAD-11 · rescan 구간: 최대 확률이 threshold 미만이면 `.tolist()`와 `from_probs` 생략
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/vad.py:155-161,184`
- **내용**: 구간마다 `fast.probs(wav).tolist()`로 Python float list를 만들고 silero의 Python 상태 기계를 창마다 돈다(GIL 보유). rescan 구간은 1차 pass가 침묵으로 본 곳이라 대부분 결과가 `[]`다. → batched 확률 텐서 p에 대해 `float(p.max()) < options["threshold"]`이면 `_silero_spans`가 바로 `[]`를 돌려준다. 비교는 Python float로 한다: float32 텐서와 직접 비교하면 threshold가 float32로 반올림되어(예: 0.7) 경계 값에서 판정이 달라질 수 있다.
- **효과와 무손실 근거**: `.tolist()` 창당 약 0.03 µs와 상태 기계 창당 약 0.3-0.5 µs(정적 추정, 측정 없음)로 rescan 5,000-7,900창에 2-4 ms다. 35-59 s짜리 항목에서 측정 noise 아래라 A/B로 확인할 수 없다. (정적 추정) / silero의 상태 기계는 `speech_prob >= threshold`에서만 발화를 연다(가정: silero-vad 6.2의 구현). 최대값이 threshold 미만이면 결과는 `[]`다.
- **검증 판정**: 사실 부분 확인 · 이득 미미 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 코드 쪽 서술(vad.py:184의 `.tolist()`, 160행의 `from_probs`)은 맞지만, "rescan 구간 대부분이 []"라는 비율은 기록에 없고 silero-vad 6.2.3의 상태 기계가 `speech_prob >= threshold`에서만 발화를 연다는 전제는 .venv를 읽지 않아 확인 불가다. `_one_call_probs`는 list를 돌려주는 계약이고 tests/test_vad.py:367-371이 그 형태를 비교하므로, 텐서 비교 대신 `_silero_spans`에서 `max(probs) < options["threshold"]`를 list에 쓰면 float32 반올림 문제가 없고 `audio_forward` fallback에도 적용된다. NaN이 섞이면 건너뛰지 않고 기존 경로로 가야 한다. 가장 강한 반론은 2-4 ms를 위해 라이브러리 내부 의미에 새 결합을 만든다는 점이므로, 실제 silero로 threshold별 `from_probs(...) == []` test가 MSI에서 통과할 때만 넣고 우선순위는 최하다.

#### VAD-15 · energy VAD: audible mask와 `db[audible]`을 한 번만 만들고 percentile 10, 90을 한 호출로
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/pipeline/stages/vad.py:253-256,302`
- **내용**: `noise_floor_db`가 `db > _DIGITAL_SILENCE_DBFS`와 `db[audible]`을 만들어 p10을 구하고, `energy_vad`가 같은 mask와 fancy-index 복사를 다시 만들어 p90을 구한다: F frame에 대해 mask 2회, 복사 2회, partition 2회다. → 내부 helper가 `audible`과 `v = db[audible]`을 한 번 만들고 `np.percentile(v, [10, 90])`으로 둘을 함께 구해 `noise_floor_db`의 논리와 `energy_vad`에 넘긴다. `noise_floor_db`의 공개 signature는 유지한다.
- **효과와 무손실 근거**: 36만 frame에서 mask 1회, fancy-index 사본 1회, partition 1회가 빠져 60분당 약 2-5 ms(정적 추정)이고 5분 파일에서는 0.5 ms 미만이다. energy backend에만 해당하며 측정 noise 아래다. (정적 추정) / percentile은 같은 순서 통계와 같은 선형 보간식이므로 값이 같다. test로 확인한다.
- **검증 판정**: 사실 확인 · 이득 미미 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 253-256행과 302행이 같은 mask와 `db[audible]` 사본을 두 번 만든다는 서술은 맞고, `noise_floor_db`의 호출자는 `energy_vad`뿐이라 내부 helper로 바꿔도 밖에서 보이는 형태는 같다. `np.percentile(v, [10, 90])`은 같은 순서 통계와 같은 선형 보간식을 원소별로 쓰므로 값이 같을 것으로 보지만 numpy 구현에 기대는 주장이라 test로 증명해야 한다: 원소 1개, 전부 같은 값, NaN이 섞인 dB 열(mask가 걸러 냄), audible이 없는 경우(None 반환이 먼저)를 넣는다. 속도 이득은 사실상 없으므로 계획에서는 VAD-13이나 VAD-14와 같은 변경 묶음에 넣는 code health 항목으로만 둔다.

#### VAD-16 · 파이프라인에서 도달하지 않는 resample 분기의 이중 복사와 낡은 주석
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 other · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/pipeline/stages/vad.py:116-120,131-133; src/audioanalizer/pipeline/stages/ingest.py:83`
- **내용**: ingest가 항상 `ctx.sample_rate = TARGET_SR`(16000)을 주므로 Vad stage에서 116-120행은 실행되지 않는다. 다른 rate로 직접 부르면 `resample_poly(...).astype(np.float32)`가 결과를 한 번 더 복사할 수 있다(float32 입력에 대한 scipy 출력 dtype은 미확인). 주석 "~190 model calls per minute"(133행)는 실제 1,875창/분과 다르다. → `.astype(np.float32, copy=False)`로 바꾸고 주석을 분당 1,875창으로 고친다. 분기는 직접 호출자(test, bench)를 위해 둔다.
- **효과와 무손실 근거**: 파이프라인에서는 0이다: `silero_regions`의 호출자는 vad.py:85와 test뿐이고(bench, scripts에 없음) ingest.py:83이 항상 16000을 준다. 직접 호출에서만 전체 길이 float32 사본 1개(초당 64 KB)가 빠진다. (정적 추정) / 같은 값의 배열을 복사 없이 넘길 뿐이다.
- **검증 판정**: 사실 확인 · 이득 미미 · 손실 구성상 없음 · 판정 유지. 사실 관계는 맞다: 133행의 "~190 model calls per minute"는 16000 x 60 / 512 = 1,875창과 10배 어긋나고, batched 경로에서는 창별 model call 자체가 없어 주석 전체가 낡았다(R54가 불일치만 기록). `astype(np.float32)`는 dtype이 같아도 기본값 copy=True라 항상 복사하므로 `copy=False`는 같은 값을 복사 없이 넘길 뿐이고, float64 입력이면 지금처럼 변환된다. scipy가 float32 입력에 float32를 돌려주는지는 이 환경에서 확인 불가이나 어느 쪽이든 값은 같다. 속도 항목이 아니라 주석 정정과 code health 항목으로만 계획에 넣어야 한다.

#### MED-05 · 16 kHz mono 입력: LevelMeter를 ingest 뒤의 스레드로 미루고 audio_quality에서 join
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 concurrency · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/ingest.py:50,67-71,86; src/audioanalizer/dsp.py:669-706; src/audioanalizer/pipeline/stages/audio_quality.py:126-128; src/audioanalizer/media.py:336-339`
- **내용**: meter가 decode 루프 안에서 돌고 `meter.result()`(ingest.py:86)까지 ingest가 기다린다. quick suite의 ingest 0.16-0.24 s [R44]에서 16 kHz wav / flac 디코딩은 작고 대부분이 meter다(laptop profile: 16 kHz mono 60분 measure_levels 3.78 s = 5분당 0.31 s, cProfile 포함). → native rate가 16 kHz이고 mono이면 decode에 meter를 주지 않고 블록 길이 목록만 기록한다. ingest 끝에서 스레드가 `ctx.audio[a:b].reshape(-1, 1)`을 같은 분할로 `push`하고 결과를 handle에 담아 `ctx.extras["levels"]`에 둔다. audio_quality가 읽기 직전에 join하고 handle은 예외를 다시 던진다. 다른 입력은 MED-01 경로를 쓴다.
- **효과와 무손실 근거**: 상한은 ingest 0.16-0.24 s(R44) 중 meter 몫 약 0.1-0.15 s다. meter thread가 GIL-bound인 pyannote import thread와 VAD 옆에서 돌면 느려지고(R44: load thread 옆 ingest 0.47-0.51 s) Python 접착부만큼 GIL을 나눠 쓰므로 순이득은 0-0.1 s로 보며, quick suite의 잡음보다 작다. (로그에서 유도) / identity 경로의 복사본과 같은 float32 값을 같은 블록 분할, 같은 순서로 push한다.
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 가능 · 판정 가드 조건부 유지. meter가 decode loop 안에서 돌고 ingest가 result()까지 기다리는 것은 맞다. 인용한 laptop 수치(3.78 s / 60분, push 55회)는 ingest의 32,768 frame 블록이 아니라 audio_quality의 fallback(measure_levels, 2^20 표본 블록)에서 나온 것이고, '대부분이 meter'는 측정된 적이 없다. 같은 값과 같은 분할이라는 논거는 native 16 kHz, channels == 1, 영상 아님(skip과 trim 없음)일 때만 성립하므로 Levels 전 필드 동일 테스트가 필요하다; fallback의 다른 분할을 쓰면 energy 합의 순서가 달라져 E2가 된다. 손실 시나리오: meter 실패가 지금은 ingest에서 run을 중단시키지만 옮긴 뒤에는 audio_quality의 STAGE_FAILED가 되고, audio_quality가 빠진 stage 목록에서는 handle이 ctx.extras에 남아 join되지 않는다. guard: handle은 audio_quality의 pop(126행)에서만 풀고 runner가 남은 handle을 정리하며, 짧은 입력은 inline으로 둔다. scipy의 sosfilt와 upfirdn이 GIL을 푸는지는 확인 불가이고, R48에서 VAD의 절감이 pyannote 대기로 바뀐 전례가 있으므로 ingest 끝에서 diarization 끝까지의 front timer를 interleave해 먼저 재고 잡음 안이면 넣지 않는다.

#### MED-10 · StreamResampler._run이 10 s 블록마다 FIR을 다시 설계하고 buffer 전체를 concatenate
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 numerics · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/media.py:355-370 (같은 패턴: src/audioanalizer/dsp.py:733)`
- **내용**: `resample_poly`가 호출마다 firwin(44.1 kHz는 8,821 tap, Kaiser 창)을 다시 계산한다. `np.concatenate(self._buf)`(media.py:356)는 블록 전체(44.1 kHz stereo 약 3.5 MB)를 복사한다. 100분에 600회다. → `__init__`에서 `h = firwin(2 * half_len + 1, 1 / max(up, down), window=("kaiser", 5.0)).astype(np.float32)`를 한 번 만들어 `resample_poly(..., window=h)`로 넘긴다(scipy가 복사한 뒤 같은 dtype으로 `h *= up`). buffer는 block + 2·pad + 여유 크기의 사전 할당 배열에 블록을 바로 쓴다.
- **효과와 무손실 근거**: firwin 재설계는 44.1 kHz(8,821 tap) 100분에 0.1-0.3 s, 48 kHz(61 tap)는 약 0.04 s다. buffer 사전 할당은 memcpy 양이 같아(push 때 한 번 복사) 3.5 MB 할당과 page fault 600회분, 0.2 s 이하만 준다(미측정). quick suite는 0이다. (정적 추정) / scipy 내부 경로와 같은 식으로 만든 계수를 같은 dtype으로 넘기므로 upfirdn 입력이 같다. scipy 버전별 dtype 처리 차이는 테스트로 고정한다.
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. tap 수(8,821), 600회, block마다의 concatenate(356)는 맞다. 'memcpy 2.1 GB가 없어진다'는 틀렸다: 지금은 push가 view만 쌓고 _run에서 한 번 복사하며, 제안은 push에서 한 번 복사하므로 양이 같다. 계수 전달은 scipy가 내부에서 'float64 firwin -> x.dtype으로 cast -> h *= up' 순서일 때만 bit-identical이다. pyproject는 scipy>=1.12로 열려 있어 버전에 따라 E2가 될 수 있으므로 window 인자 유무를 array_equal로 비교하고, 다르면 지금 경로로 돌아가는 자기 검사를 둬야 한다. firwin 부분만 넣고 buffer 재작성은 빼는 것이 낫다. dsp.py:733의 true peak도 block마다 같은 설계를 반복한다.

#### VAD-03 · `batched()`의 자기 검사(63창 + 첫 `audio_forward`)를 1차 pass와 동시에 실행
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 concurrency · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/_silero_batch.py:181-206; src/audioanalizer/pipeline/stages/vad.py:179-184; src/audioanalizer/pipeline/stages/vad.py:66-67,95-101`
- **내용**: 모델 객체당 1회, 1차 pass 전에 직렬로 `candidate.probs(wav)`와 `model.audio_forward(wav, 16000)`(201행; 이 모델의 TorchScript 그래프 첫 실행)를 돌려 `torch.equal`로 비교한다. fresh process마다 치른다. R53의 같은 세션 첫 호출 1.89 s 대 둘째 1.57 s는 첫 호출 고정비가 약 0.3 s 이하임을 시사한다(pool 생성, script 포함). → shape, dtype 검사(110-113행)를 통과하면 후보를 바로 돌려주고, 값 검사는 pool의 task 하나로 제출한다(task 안에서 후보의 front는 inline: 값은 worker 수와 무관, tests/test_vad.py:407). `silero_regions`는 `from_probs` 전에 그 future를 확인하고, False나 예외면 `_BATCHED[model] = None`으로 두고 1차 pass를 `audio_forward` 경로로 다시 계산한다. 대안: 판정을 디스크에 보관한다(key: silero_vad.jit의 sha256, torch와 silero_vad 버전, CPU 이름, `_silero_batch.py`의 hash).
- **효과와 무손실 근거**: 상한은 자기 검사 시간(추정 0.1-0.3 s, 미측정)이고 fresh process당 1회다. quick 항목의 wall 이득은 0으로 본다: front가 pyannote import에 묶여 있다(R48: VAD -0.77 s에도 front 12.82 -> 12.83 s). (측정 필요) / 검사를 통과하면 쓰이는 값은 지금과 같은 후보의 값이고, 실패하면 지금과 같은 `audio_forward` 경로의 값이다. 검사 자체는 그대로 수행된다.
- **검증 판정**: 사실 확인 · 이득 과대 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 코드 사실은 맞다: 검사는 모델 객체당 1회(`_BATCHED`)이고 63창의 `candidate.probs`와 warm-up 없는 첫 `audio_forward`다. 그러나 VAD는 quick 항목에서 critical path 밖이고(R48, R53), 같은 프로세스의 반복 실행은 VAD-12(프로세스 단위 모델)가 검사 자체를 없애므로 남는 이득이 거의 없다. 디스크에 판정을 보관하는 대안은 기각한다: bit 동일성은 BLAS thread 수, CPU 분기, 환경 변수에 달려 있어 key가 놓치면 rule (1)의 실행 시 방어가 사라진다. 동시 실행안의 guard: 검사 task 안의 front는 inline으로 강제하고(같은 pool에 다시 제출하면 교착), future는 `from_probs`와 rescan 전에 확인하며, 실패 시의 재계산 경로와 `_BATCHED[model] is None`을 tests/test_vad.py:464 방식으로 시험한다. 먼저 MSI에서 `batched()` 첫 호출의 wall을 재고 0.05 s 미만이면 버린다.

#### VAD-05 · 개발 루프 전용: VAD span을 ingest의 sha256 key로 디스크에 보관(opt-in)
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 dev-loop · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/vad.py:69-93; src/audioanalizer/pipeline/stages/ingest.py:92; bench/run_asr.py:290-297`
- **내용**: 같은 파일을 다시 분석해도(bench 재실행) VAD 전체를 다시 계산한다: 발화 세트당 3.4-3.6 s(R53), meeting 0.9 s(R48). 입력 파일의 sha256은 ingest가 이미 계산한다(ingest.py:92). → 환경 변수(예: `AUDIOANALIZER_VAD_CACHE=<dir>`)가 있을 때만, key = (입력 sha256, 표본 수, `VadConfig` 전 필드, silero_vad, torch, miniaudio, scipy 버전, silero_vad.jit의 sha256, vad.py와 `_silero_batch.py`의 hash)로 정수 표본 span 목록(JSON)을 읽고 쓴다. 기본은 꺼짐이고 timing A/B에서는 쓰지 않는다. 오디오 배열을 직접 받는 run_asr 경로는 배열 bytes의 sha256을 key로 쓴다.
- **효과와 무손실 근거**: 제품(기본 설정, 첫 실행)에서는 0이다. opt-in warm 재실행에서도 meeting은 wall 0이다(R48: VAD 1.66 -> 0.90 s에도 front 12.82 -> 12.83 s, pyannote 대기에 가려짐). 발화 세트(run_asr)에서만 세트당 최대 3.4-3.6 s(R53)이고, key를 배열 hash로 바꾸면 그 비용(100분 384 MB에 약 0.3-1 s 추정)만큼 준다. (로그에서 유도) / key가 결과를 결정하는 입력, 설정, 코드, 버전을 모두 담으면 저장된 span은 계산될 span과 같다.
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 가능 · 판정 가드 조건부 유지. ingest.py:92의 sha256과 vad.py의 전체 재계산은 사실이나, meeting의 0.9 s는 critical path 밖이라 절감이 아니고 run_asr에서 VAD가 critical path인지는 registry가 엇갈린다(R53 대 R54; run_asr.py에는 preload나 thread가 없다). 제안 그대로면 손실 시나리오가 둘이다. (1) cache hit가 `_load_silero`를 건너뛰면 silero import가 남기는 `torch.set_num_threads(1)`(R41)이 사라져 이후 CPU torch 연산의 thread 수가 달라지고, R51처럼 반올림 수준에서 출력이 달라질 수 있다: hit에서도 같은 import를 하거나 thread 수를 명시적으로 맞춰야 한다. (2) 파일 sha256 + 표본 수 key는 decode 쪽 코드(media.py, winmf.py, resampler, OS codec) 변화를 못 잡으므로 `ctx.audio` bytes의 hash를 key로 써야 하고, `torch.get_num_threads()`와 CPU 식별도 넣어야 한다(R51: 4 thread에서 확률 변화; 저장소가 OneDrive라 cache 폴더가 두 PC에 공유될 수 있다). hit에서도 `pipeline_info.vad`와 NO_SPEECH 경고를 재현해야 하고, silero가 로드되지 않는 환경에서는 cache를 쓰지 않아야 한다. 가장 강한 반론은 제품 속도와 무관한 개발 편의이며 bench가 VAD 회귀를 가릴 수 있다는 점이므로, timing과 정확도 A/B에서는 금지하고 우선순위는 최하로 둔다.

#### VAD-08 · `_probs`의 파형 전체 복사(`padded`) 제거: 첫 block과 마지막 block만 zero-pad
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 memory-ram · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/_silero_batch.py:130-133`
- **내용**: `padded = torch.zeros(CONTEXT + n * FRAME)` 뒤 `padded[CONTEXT:CONTEXT + wav.shape[0]] = wav`가 앞 64개의 0과 끝의 0 채움을 위해 파형 전체를 복사한다: 64 KB/초(5분 19 MB, 100분 384 MB)이고 rescan 구간마다 다시 한다. → block이 첫 창도 마지막 부분 창도 포함하지 않으면 `wav[a*512 - 64 : (a + m)*512].unfold(0, 576, 512)`를 그대로 쓴다. 첫 block과 `len(wav) % 512 != 0`인 마지막 block만 작은 zero-pad 텐서(block·512 + 64 표본 이하, 약 1 MB)를 만든다.
- **효과와 무손실 근거**: VAD 중 일시 RAM이 64 KB/초 준다(5분 -19 MB, 100분 -384 MB). 복사 시간은 100분에 약 0.1-0.2 s(추정)이다. VAD 시점은 peak RAM(STT 단계)이 아니고 quick meeting에서는 critical path 밖이라 peak와 wall 지표는 변하지 않는다. (정적 추정) / conv에 들어가는 576개 값이 창마다 같다. `F.pad`가 어차피 새 텐서를 만들므로 storage 배치는 결과에 관여하지 않는다.
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 유지. 복사와 크기(16,000 표본 x 4 B = 64 KB/초)는 코드와 맞다. vad.py:122의 wav는 연속 float32(ctx.audio의 zero-copy)라서 unfold view를 바로 써도 `F.pad`에 들어가는 576개 값이 같다. 유일한 손실 시나리오는 rescan 구간의 첫 창이 0 대신 구간 앞의 실제 표본을 읽는 index 실수다. tests/test_vad.py:399의 (100, 613), (3000, 4023) 구간에 길이 512k, 512k±1, BLOCK*512, BLOCK*512+1을 더해 `audio_forward`와 `torch.equal`로 비교하면 막힌다. 작은 pad 텐서에는 `dtype=torch.float32`를 명시한다(지금의 `torch.zeros`는 프로세스 전역 default dtype을 따른다).

#### VAD-13 · energy VAD `frame_rms_db`: 표본 제곱을 한 번만 하고 strided view에서 바로 평균
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/vad.py:222-235`
- **내용**: frame이 50 % 겹치므로(20 ms / 10 ms) 표본마다 float64 변환과 제곱을 두 번 한다. chunk마다 gather 복사(`astype`, 16 kHz에서 8192×320×8 B = 21 MB)와 `f * f`(또 21 MB)를 만든다. laptop profile에서 `energy_vad`는 60분에 0.575 s이고 반복 자체는 0.069 s다(cProfile, 1회 측정, 참고용). → chunk의 표본 구간 `x[a*hop : (a + k - 1)*hop + frame]`을 float64로 한 번 변환해 제곱한 `sq`를 만들고 `np.mean(sliding_window_view(sq, frame)[::hop], axis=1)`을 쓴다. 각 frame은 같은 float64 제곱값을 같은 순서로 더한다.
- **효과와 무손실 근거**: laptop profile에서 `energy_vad`가 60분에 0.575 s(자기 시간 0.069 s)이므로 `frame_rms_db`는 0.5 s 이하이고(profile 목록에 함수 자체의 행은 없어 정확한 몫은 확인 불가), 30-45 %면 60분당 0.15-0.2 s, 5분에 약 0.015 s다. energy backend(model-free, silero fallback)에만 해당하고 cProfile 1회 측정이다. (정적 추정) / 원소별 연산과 행 안의 합산 대상, 순서가 같다. numpy가 strided 2-D view의 axis=1 reduce에서도 연속 복사본과 같은 행별 합산을 하는지는 `np.array_equal`로 증명해야 한다.
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 227-232행과 21 MB(8192 x 320 x 8 B) gather 사본, `f * f` 사본은 서술대로이고 `frame_rms_db`의 호출자는 `energy_vad` 하나뿐이다. 제안은 chunk당 일시 메모리를 약 42 MB에서 약 21 MB로 줄이므로 peak RAM은 늘지 않는다. 위험은 하나다: numpy의 axis=1 reduce가 연속 배열(strides 2560, 8)과 겹치는 strided view(strides 1280, 8)에서 같은 행별 pairwise 합산을 하는지는 구현 세부라, dB의 마지막 비트가 달라지면 threshold와 hysteresis 판정이 뒤집힐 수 있다. 그래서 MSI의 numpy와 Python 3.11-3.13에서 `db`가 `np.array_equal`임을 sr 8000 / 16000 / 44100, frame보다 짧은 입력, 마지막 chunk 경계, hop이 frame보다 큰 경우로 확인하고 하나라도 깨지면 폐기한다. "두 번 제곱"은 frame / hop = 2인 기본값에서만 맞는 표현이다.

#### VAD-14 · energy VAD 히스테리시스 상태 기계를 numpy로(마지막 사건 index의 누적 최대)
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 vectorization · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/pipeline/stages/vad.py:306-319`
- **내용**: frame마다 Python 반복(100·T회)에서 numpy scalar 비교와 `times[i]` indexing을 한다: 60분에 약 0.07 s(laptop profile의 self 0.069 s, 참고용)이고 GIL을 쥔다. → `up = db > threshold`, `down = db < low`로 두고 사건 index `np.where(up | down, np.arange(F), -1)`의 `np.maximum.accumulate`로 각 frame의 마지막 사건을 구한다. `state = (last >= 0) & up[last]`의 False→True 위치의 `times[i]`가 start, True→False 위치의 `times[i]`가 end이고 끝까지 열려 있으면 `duration`이다. 병합, 제거, padding 반복(321-342)은 영역 수에만 비례하므로 둔다.
- **효과와 무손실 근거**: energy backend(model-free 또는 Silero 로드 실패)에서만 60분당 약 0.05-0.07 s다(laptop profile의 energy_vad self 0.069 s가 상한이고, 36만 frame x 약 0.2 µs와 맞는다). Silero 경로와 quick suite에서는 0이다. (정적 추정) / 같은 double 비교와 같은 `times` 원소를 쓴다. `hysteresis_db >= 0`이면 up과 down이 동시에 참일 수 없어 상태는 마지막 사건의 종류와 같다.
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 유지. 코드와 일치한다: 반복은 frame당 한 번이고, `hysteresis_db`를 넘기는 호출자는 저장소에 없다(grep: 정의부뿐, 항상 6.0). `low = threshold - hysteresis_db <= threshold`이면 up과 down이 동시에 참일 수 없어 상태는 마지막 사건의 종류와 같고, NaN dB나 NaN threshold에서는 양쪽 모두 사건이 없어 동치다. start와 end는 같은 `times[i]` double이고 끝이 열려 있으면 `duration`이므로 뒤의 병합, 제거, padding 산술도 같다. guard는 `hysteresis_db < 0`일 때 기존 반복 유지와, 임의 dB 열(동률, threshold와 같은 값, NaN, 전부 speech, 1 frame)에서 영역 목록이 `==`임을 보는 test다. 가장 강한 반론은 이득이 micro라는 점이고, 약 30 frame 미만의 초단편에서는 numpy 호출 고정비(약 20 µs)가 반복보다 클 수 있으니 엄밀히 하려면 작은 F에서는 반복을 남긴다.

#### VAD-07 · LSTM 입력측 addmm(W_ih·x + b_ih)을 front worker로 옮기고 직렬 step은 재귀측만 계산
- **등급**: 영향 C · 정확성 E1 · 공수 M · 우선순위 P3 · 분류 concurrency · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/_silero_batch.py:84-90; src/audioanalizer/_silero_batch.py:157-168`
- **내용**: `torch.lstm_cell(e[t:t+1], [h, c], ...)`(88행)은 창마다 입력측과 재귀측 addmm(각 65.5k MAC)을 모두 직렬 구간에서 한다. 입력측은 상태와 무관하다. worker는 front가 LSTM보다 빨라 절반가량 쉰다(front 약 22 µs/창 대 LSTM 40.7 µs/창). → `_front`가 끝에서 창별로 `torch.addmm(b_ih, y[i:i+1], w_ih.t())`(cell 내부와 같은 [1,128] 호출)를 돌려 [m,512]를 함께 돌려준다. `_steps`는 `g = torch.addmm(b_hh, h, w_hh.t()).add_(pre[t:t+1])`, `chunk(4, 1)`, sigmoid(i, f, o), tanh(g), `c = f*c + i*g`, `h = o*tanh(c)`를 ATen cell과 같은 순서로 계산한다. block 전체를 addmm 한 번으로 묶는 변형은 MSI의 BLAS에서 행별 비트가 같다고 측정될 때만 쓴다.
- **효과와 무손실 근거**: 직렬 step에서 addmm 하나(65.5k MAC, 약 5-10 µs 추정)가 빠지고 TorchScript 연산 약 10개가 늘어 순이익은 -5 ~ +15 %로 부호부터 불확실하다. meeting은 VAD 시간 ±0.05 s(wall 0), 100분은 LSTM 7.6 s 중 0-1 s다. (측정 필요) / 각 연산이 같은 kernel, 같은 모양, 같은 순서다. ATen cell의 내부 순서(`linear_hh(hx).add_(linear_ih(input))`)에 대한 가정은 `torch.equal`로 증명해야 한다.
- **검증 판정**: 사실 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 88행, 157-168행의 서술과 front 약 22 µs/창(2.54 s / 28,974창 / 4 worker) 대 LSTM 40.7 µs는 맞다. ATen cell의 내부 순서는 저장소 밖 사실이라 여기서는 확인 불가이고 `torch.equal`로만 증명된다. 손실 시나리오 (1): worker의 창별 addmm을 Python loop로 돌리면 block당 512개 호출이 GIL을 다투어 pyannote import 옆에서 느려진다(R30의 bg-loop). TorchScript loop로만 한다. 손실 시나리오 (2): `AUDIOANALIZER_CPU_THREADS=1`(pool 없음)에서는 총 연산이 늘어 느려진다. worker 2 이상일 때만 쓰고 두 경로를 모두 시험한다. torch 버전이 바뀌어 순서 가정이 깨지면 검사가 `audio_forward`(2.2배 느림)로 조용히 돌리므로 `batched(model) is not None` test를 유지한다. `_steps` 단독 timer에서 5 % 이상이고 corpus 0개 차이일 때만 진행한다.

#### VAD-09 · 파일 맨 앞 rescan 구간: 1차 pass의 확률을 재사용하고 마지막 부분 창만 계산
- **등급**: 영향 C · 정확성 E1 · 공수 M · 우선순위 P3 · 분류 redundant-work · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/vad.py:205-209; src/audioanalizer/_silero_batch.py:129-146`
- **내용**: 첫 span 앞이 2 s 이상이면 `wav[0:b]`를 처음부터 다시 돈다. 이 구간은 격자(시작 0), 앞 문맥(0), 초기 상태(0)가 1차 pass와 같아 창 0..q-1(q = b // 512)의 확률이 1차 pass와 같은 계산이다. 다른 것은 0으로 채워지는 마지막 부분 창 하나다(b = 512m − 480이면 실표본 32개). 다른 구간은 격자가 480 샘플 어긋나 재사용할 수 없다. → `_probs`가 block 경계마다 (h, c)를 보관하고(block당 256 float) 1차 pass의 확률 텐서를 `_rescan_gaps`에 넘긴다. 맨 앞 구간은 `probs[:q]`를 그대로 쓰고, q가 속한 block의 경계 상태에서 그 block의 창들(511개 이하)과 수정된 마지막 창의 front, LSTM만 다시 돌아 q번째 확률을 얻는다. b가 512의 배수면 재계산이 없다.
- **효과와 무손실 근거**: 식 (31.25·L - 512)창 x 45-63 µs는 맞다: 맨 앞 침묵이 16.4 s 미만이면 block 0을 다시 돌아 절감이 0이고, 60 s에서 0.06-0.09 s다. quick suite 여섯 항목에서는 0으로 추정되고, VAD-01이 들어가면 창당 41-45 µs로 더 줄어든다. (정적 추정) / 같은 입력과 같은 상태 재귀이므로 같은 비트다. block 구성 독립성은 기존 test가 보인다. 마지막 부분 창은 생략하지 않고 정확히 계산한다.
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 맨 앞 구간이 격자, 앞 문맥, 초기 상태에서 1차 pass와 같다는 서술은 코드와 맞고(edges의 첫 값 0, `_probs`의 zero context), `speech_pad_ms` 기본값 30(config.py:344)에서 b = 512m - 480이라는 것은 silero 내부라 확인 불가이나 제안은 임의의 b에서 성립한다. 제안 그대로는 effort M에 비해 얻는 파일이 드물고 block 경계 snapshot의 실수가 VAD 경계(R50의 정확도 제약)에 닿으므로 우선순위가 낮다. 더 값진 특수형이 있다: 1차 pass가 발화를 하나도 못 찾으면 edges가 [0, len(wav)]가 되어 `_rescan_gaps`가 파일 전체를 같은 입력과 같은 0 상태로 한 번 더 돌고, 결과는 결정적으로 다시 []이므로 `spans`가 비면 바로 []를 돌려주는 한 줄이 무발화 파일의 VAD를 절반으로 줄인다(분당 약 84 ms, 같은 값의 재사용이라 E0). guard는 batched 경로에만 적용하고 앞 침묵 3 / 20 / 60 s와 무발화 파일에서 확률 `torch.equal`과 span 동일을 확인하는 것이다.

### 6.3.5 조건부 후보 (E3: 출력이 바뀔 수 있어 A/B 규칙으로 동등 이상이 증명될 때만)

#### LGP-03 · CPU-only 모드에서 silero import가 남긴 torch 1-thread 설정이 모든 모델 forward에 상속된다
- **등급**: 영향 S · 정확성 E3 · 공수 S · 우선순위 X · 분류 config-ops · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/vad.py:95-101 (import는 :98; 복원 호출 없음은 src grep 0건으로 확인)`
- **현재 동작**: `from silero_vad import load_silero_vad`(vad.py:98)의 import가 프로세스 전체에 `torch.set_num_threads(1)`을 남긴다(R41, registry 근거). 저장소에는 thread 수를 되돌리는 호출이 없다(src grep 0건). GPU 모드에서는 이후 CPU torch 연산이 feature 추출 정도라 영향이 작다. device=cpu에서는 pyannote, ECAPA, Whisper, Granite, Qwen3-ASR, aligner, DiCoW, AST forward가 모두 intra-op 1 thread로 돈다.
- **제안**: silero import 직전에 `torch.get_num_threads()`를 기록한다. Silero의 두 pass(1 thread 유지, R51)가 끝난 뒤 device가 cpu일 때만 그 값으로 `torch.set_num_threads`를 되돌린다. GPU 모드와 model-free 모드는 건드리지 않는다.
- **기대 효과**: GPU 모드(측정된 예산 전부)와 model-free에서는 0이다. CPU-only 모드에서 전제(R41)가 맞으면 행렬곱 위주 forward가 1 -> 6 core로 수 배 빨라질 수 있으나, CPU-only 기준 측정이 전혀 없어 수치는 확인 불가다. (분석가 원추정: CPU-only 모드의 STT와 diarization wall이 수 배 줄 것으로 기대하나 수치는 측정 필요다. CPU-only quick item 하나를 threads 1 대 복원값으로 A/B한다.; 근거 유형: 측정 필요)
- **무손실 근거**: multi-thread BLAS / oneDNN kernel은 합산 순서가 달라 logits가 반올림 수준에서 변하고 argmax와 beam이 뒤집힐 수 있다(R51: Silero 확률 1,199-1,926개 변화). CPU-only 모드 한정 A/B 통과 때만 채택 가능하다.
- **잃을 수 있는 것**: CPU-only 출력(텍스트 포함)이 바뀔 수 있다. prosody child와 dsp thread pool과의 oversubscription 가능성이 있다. GPU 모드 출력은 불변이어야 하며 이를 테스트로 고정한다.
- **검증 방법**: CPU-only로 fleurs_en_us 일부와 mix_de를 양쪽으로 돌려 WER / CER와 wall을 비교한다. GPU 모드에서 `torch.get_num_threads()`가 현행과 같음을 단언하는 테스트를 둔다.
- **선행 기록**: R41 (OPEN, 추적된 적 없음), R51 (검증: 일부 선행)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 가능 · 판정 조건부(E3). 저장소에 thread 수를 건드리는 호출이 없다는 것은 확인했다(유일한 관련 코드는 scripts/accent_norms.py:321-322의 env 설정). import가 1 thread를 남긴다는 사실과 worker thread에도 적용된다는 것은 R41의 인용일 뿐이고, silero-vad source(.venv)는 읽지 않았으며 CPU-only에서 어느 forward가 실제로 1 thread인지는 측정된 적이 없다: 확인 불가다. 손실 시나리오: (1) CPU-only 출력이 kernel의 합산 순서 변화로 바뀐다(E3; CPU-only A/B 기준 arm부터 만들어야 한다). (2) 같은 프로세스의 두 번째 analyze()에서는 silero가 이미 import되어 1 thread 설정이 다시 실행되지 않으므로, 복원 뒤의 VAD가 N thread로 돌아 확률이 달라진다(R51: 4 thread에서 1,199-1,926개): VAD가 매 호출 자기 구간에서 1 thread를 명시적으로 설정하고 되돌려야 한다. (3) 그 전환은 프로세스 전역이라 VAD 옆의 background load나 torch 연산과 겹치면 비결정적이 된다. (4) prosody child와 dsp pool(4 thread) 옆에서 oversubscription으로 tail이 느려질 수 있다. 먼저 MSI에서 CPU-only로 stage와 thread별 `torch.get_num_threads()`를 찍어 전제를 확인하고, 그다음 quick item 하나로 thread 1 대 복원값의 wall, WER / CER, peak RAM을 A/B한다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 조건부(E3) · 손실 가능. 독립 추정: GPU 모드(측정된 307 s 전부)와 model-free는 0 s다: 제안이 device=cpu일 때만 thread 수를 되돌리기 때문이다. CPU-only는 기준 측정이 전혀 없어 수치는 확인 불가다. 이론상 GEMM 위주 forward(Whisper, Granite, pyannote의 ResNet)는 물리 6 core에서 2-4배까지 가능하나(R136의 memory bandwidth 한계), 작은 tensor 위주 단계(ECAPA window, aligner, Silero)는 R51처럼 0이거나 음수일 수 있다. 전제부터 절반만 확인된다: silero import가 1 thread를 남긴다는 것은 R41과 `_silero_batch.py:26`의 주석뿐이고(.venv는 읽지 않았다), import는 VAD stage 안, 즉 주 스레드에서 일어난다(vad.py:76, 98). 내 기억으로 torch의 `set_num_threads`는 OpenMP build에서 호출한 스레드의 값과 전역 기본값을 바꾸고, 다른 스레드는 자기 첫 torch 연산 때 그 기본값을 읽는다(확신 없음: MSI에서 스레드별 `torch.get_num_threads()`와 `torch.__config__.parallel_info()`로 확인). 이것이 맞다면 '모든 forward가 1 thread'는 주 스레드와 import 뒤에 처음 torch를 쓴 스레드에만 참이고, 복원 뒤에는 어느 forward가 1이고 어느 것이 N인지가 스레드의 첫 연산 시점(prefetch, ahead, beside 스레드)에 달려 실행마다 달라질 수 있다: 결정성 손실이다. 추가 손실: 같은 프로세스의 두 번째 analyze()에서 VAD의 LSTM과 fallback이 주 스레드의 N thread로 돌아 확률이 바뀐다(R51: 4 thread에서 1,199-1,926개). 또 지금은 1 thread라 기계와 무관한 CPU-only 출력이 core 수에 의존하게 된다. guard: VAD가 매 호출 1을 명시적으로 설정하고 되돌리며, forward를 돌리는 모든 스레드가 시작할 때 thread 수를 명시적으로 설정하고, dsp pool(4)과 prosody child 옆의 oversubscription을 stage별 wall로 확인한다. CPU-only 기준 arm을 먼저 만들고 WER / CER, stage별 wall(느려지는 stage 없음), peak RAM의 A/B를 통과할 때만 채택한다. GPU 모드에서 thread 수가 불변임을 테스트로 고정한다.

#### VAD-06 · [E3 주의] 창별 `lstm_cell` 반복을 block당 `torch.lstm` 한 번으로
- **등급**: 영향 B · 정확성 E3 · 공수 S · 우선순위 X · 분류 batching · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/_silero_batch.py:84-90; src/audioanalizer/_silero_batch.py:144`
- **현재 동작**: `_steps`가 창마다 `torch.lstm_cell`을 부른다: 40.7 µs/창(R48: 1.18 s / 28,974창)으로 산술(512×128 addmm 2회, 131k MAC)보다 step당 dispatch 비중이 크다. 이 직렬 부분이 4 worker 구성의 VAD wall 대부분이다(1.18 s / 1.31 s).
- **제안**: block마다 `torch.lstm(e[:, None, :], (h[None], c[None]), [w_ih, w_hh, b_ih, b_hh], True, 1, 0.0, False, False, False)`를 한 번 부른다. CPU float32에서 torch가 oneDNN RNN primitive를 쓰면(이 빌드에서 확인 필요) 값이 마지막 비트에서 달라질 수 있다. `torch.backends.mkldnn.flags(enabled=False)` 아래에서는 같은 C++ cell 반복이 되어 비트 동일이 기대되나 그 flag는 프로세스 전역이다.
- **기대 효과**: oneDNN 경로의 속도는 미측정이다. 산술(131k MAC/창)만으로 창당 약 10-25 µs가 남는다고 보면 LSTM 1.18 s -> 0.3-0.7 s(28,974창)다: meeting은 VAD 시간 -0.15-0.25 s(wall 0), 100분은 7.6 s 중 -3-5 s다. mkldnn을 끈 native 경로는 interpreter 몫 약 3-5 %뿐이다. (분석가 원추정: oneDNN 경로면 LSTM 부분이 수 배 빨라질 수 있다(1.18 s → 0.2-0.4 s 추정, 100분당 5-6 s). native 반복이면 interpreter 몫 약 10 %다. 모두 측정 필요다.; 근거 유형: 측정 필요)
- **무손실 근거**: 확률이 마지막 비트에서 달라지면 threshold 0.5 / 0.35 비교가 뒤집혀 span이 바뀔 수 있다. 257,832창 corpus에서 확률 0개 차이로 측정될 때만 E1로 내려간다. R47이 같은 이유로 oneDNN conv를 기각했다.
- **잃을 수 있는 것**: rule (1) 위반 가능성이 있다. mkldnn flag의 전역 변경은 다른 스레드(pyannote 로드, CPU conv)에 영향을 준다. 빌드와 CPU에 따라 결과가 다를 수 있다.
- **검증 방법**: MSI에서 corpus 전체로 `torch.equal(torch.lstm(...)[0][:, 0], _steps(...)[0])`를 확인한다. 하나라도 다르면 폐기한다.
- **선행 기록**: R47 (oneDNN conv 기각: 같은 이유가 적용될 수 있다; LSTM은 미시도), R54 (검증: 기각 이력 있으나 새 각도)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 가능 · 판정 조건부(E3). 현재 동작의 서술은 맞다(창당 `lstm_cell`, 1.18 s / 28,974창 = 40.7 µs). dispatch가 산술보다 크다는 주장은 미확인이다. CPU float32의 `torch.lstm`은 mkldnn이 켜진 빌드에서 oneDNN RNN으로 가고, 자체 GEMM과 벡터 활성 함수 때문에 마지막 비트 차이가 재귀를 따라 누적될 가능성이 높다. R47(oneDNN conv)과 R51(4 thread)이 같은 이유로 기각된 class다. `torch.backends.mkldnn.flags(enabled=False)` 변형은 허용 불가다: 프로세스 전역 flag라서 VAD와 동시에 도는 다른 thread의 CPU conv kernel 선택을 바꾼다(CPU-only 모드의 출력 변화, rule 5 위반). MSI에서 corpus 전체 `torch.equal`이 0개 차이일 때만 살아남고, 통과 가능성은 낮게 본다.

#### MED-15 · wav_tags가 홀수 길이 LIST chunk 뒤의 pad 바이트를 건너뛰지 않음
- **등급**: 영향 C · 정확성 E3 · 공수 XS · 우선순위 X · 분류 correctness-bug · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/mediainfo.py:255-267`
- **현재 동작**: 다른 chunk는 `f.seek(size + (size & 1), 1)`로 pad를 넘기지만 LIST는 `body = f.read(size)`만 한다. 홀수 길이 LIST(예: adtl) 뒤의 header가 1바이트 어긋나 이후 chunk와 LIST/INFO 태그를 놓친다.
- **제안**: LIST 분기에서 `body = f.read(size)` 뒤에 `if size & 1: f.seek(1, 1)`을 넣는다.
- **기대 효과**: 속도 이득은 0이다. 홀수 크기 LIST가 LIST/INFO 앞에 있는 비표준 wav에서만 tags가 바뀐다. (분석가 원추정: 속도 이득은 없다. 해당 파일에서 title / artist / date가 올바르게 읽힌다.; 근거 유형: 정적 추정)
- **무손실 근거**: 홀수 길이 LIST가 INFO 앞에 있는 파일에서만 tags 출력이 None에서 값으로 바뀐다(개선). 다른 파일은 그대로다.
- **잃을 수 있는 것**: 해당 파일의 출력 tags가 달라진다(의도한 수정).
- **검증 방법**: 홀수 길이 LIST/adtl 뒤에 LIST/INFO가 오는 wav fixture 테스트를 추가한다.
- **선행 기록**: 없음 (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 미미 · 손실 가능 · 판정 조건부(E3). LIST 분기가 pad를 넘기지 않는 것은 맞다(256행). 그러나 예시는 부정확하다: 규격대로 쓴 LIST는 하위 chunk가 모두 짝수로 맞춰져 크기가 항상 짝수이므로(adtl 포함) 홀수 LIST는 비표준 writer의 파일에만 있고, 그런 writer는 LIST 뒤의 pad도 쓰지 않을 수 있다. 손실 시나리오: pad 없이 홀수 LIST 뒤에 바로 LIST/INFO가 오는 파일은 지금은 태그를 읽는데 제안대로 무조건 1바이트를 넘기면 어긋나 태그를 잃는다. guard: 홀수 크기일 때 다음 1바이트를 읽어 0x00일 때만 넘긴다(chunk id는 NUL로 시작하지 않는다); pad가 있는 fixture와 없는 fixture 둘 다 테스트한다. 최적화가 아니라 출력이 바뀌는 버그 수정이고 속도 A/B 규칙으로는 승인할 수 없으므로 별도 항목으로 소유자의 결정을 받는다.

#### MED-16 · 영상의 끝 trim이 audio track이 아니라 컨테이너 전체 길이를 기준으로 함
- **등급**: 영향 C · 정확성 E3 · 공수 S · 우선순위 X · 분류 correctness-bug · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/media.py:193-194; src/audioanalizer/pipeline/stages/ingest.py:72-74; src/audioanalizer/winmf.py:365-373,569,582-585`
- **현재 동작**: `AudioStream.duration_sec`에 MF_PD_DURATION(가장 긴 stream의 길이)을 넣고 ingest가 그 길이로 `pcm`을 자른다. video가 audio보다 길면 trim이 일어나지 않아 MP3 encoder의 끝 padding(수십 ms)이 분석 신호와 duration_sec에 남는다.
- **제안**: `write_audio`가 쓴 frame 수(`frames_total`)를 돌려주고 ingest가 `round(frames_total * 16000 / out_sr)`로 자른다.
- **기대 효과**: 속도와 메모리 이득은 없다. 영상 입력에서 신호 끝 수십 ms와 duration_sec이 바뀌는 정확성 변경이다. (분석가 원추정: 속도 이득은 없다. 해당 파일에서 duration_sec과 신호 끝이 원본 audio 길이와 맞는다.; 근거 유형: 정적 추정)
- **무손실 근거**: audio와 컨테이너 길이가 다른 영상에서 신호 끝 수십 ms와 duration_sec이 바뀐다. 출력이 달라지므로 소유자 결정이 필요하다.
- **잃을 수 있는 것**: 기존 결과와 길이가 달라지는 파일이 생긴다. 끝의 padding 구간에 걸친 VAD / STT 경계가 움직일 수 있다.
- **검증 방법**: video가 audio보다 긴 mp4 fixture에서 decode 길이가 원본 frame 수와 맞는지 검사한다. 영상 항목의 WER / DER A/B가 필요하다.
- **선행 기록**: 없음 (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 미미 · 손실 가능 · 판정 조건부(E3). 모든 audio stream에 컨테이너의 MF_PD_DURATION을 넣고(193-194) ingest가 그 길이로 자르는 것(72-74), write_audio가 frames_total을 세고 돌려주지 않는 것(569, 582)은 맞다. MF_PD_DURATION이 가장 긴 stream의 길이라는 것은 코드로 확인할 수 없다. 영향 범위는 finding보다 넓다: video frame 하나(33-200 ms)만큼 컨테이너가 긴 것이 보통이라 대부분의 영상에서 지금 trim이 일어나지 않는다. 반대로 컨테이너 길이가 디코더 출력보다 짧은 파일에서는 지금 잘리는 AAC 끝 padding이 제안대로면 남는다. 따라서 거의 모든 영상의 길이가 바뀔 수 있어 A/B와 소유자 결정 없이는 넣을 수 없다. 더 안전한 형태는 min(지금 길이, round(frames_total * 16000 / out_sr))이며, 지금 trim이 듣지 않는 파일만 바뀐다. 최적화 계획이 아니라 정확성 목록으로 따로 다뤄야 한다.

### 6.3.6 기각 · 중복

- **VAD-10 · `_steps`: step마다의 `e[t:t+1]` slice를 block당 한 번의 unbind로** (`src/audioanalizer/_silero_batch.py:84-90`): `rows = e.unsqueeze(1).unbind(0)` 뒤 `for x in rows: h, c = torch.lstm_cell(x, [h, c], w_ih, w_hh, b_ih, b_hh)`로 바꾼다. 각 x는 같은 storage의 연속 [1,128] view다. **기각 사유**: 검증 탈락. 84-90행의 서술은 맞다. 그러나 없어지는 것은 slice와 select의 차이, 정수 덧셈뿐이고 list 순회에는 `__getitem__`이 새로 들어 analyst의 1-2 µs는 과대다. `lstm_cell`의 입력이 같아 값의 손실은 없다. 이득이 측정 잡음 아래이고 VAD가 critical path 밖이라 단독 항목으로는 측정된 이득이라는 채택 기준을 만족시킬 수 없다. VAD-02 (a)나 VAD-07로 `_steps`를 다시 쓸 때 함께 넣고 `_steps` 단독 timer로 재는 것만 의미가 있다.
- **VAD-12 · Silero 모델을 stage 인스턴스가 아니라 프로세스 단위로 보관** (`src/audioanalizer/pipeline/stages/vad.py:66-67,95-101; src/audioanalizer/pipeline/stages/__init__.py:20-22; src/audioanalizer/pipeline/runner.py:253; bench/run_asr.py:280; scripts/accent_norms.py:144; src/audioanalizer/_silero_batch.py:64,181-206`): 모듈 수준 `_SILERO`와 lock을 두고 `_load_silero`가 그것을 채워 돌려준다. 로드 실패는 저장하지 않아 지금처럼 매번 다시 시도하고 경고한다. **기각 사유**: 이미 채택됨. 인스턴스별 보관과 `_BATCHED` weak key 재검사는 사실이지만, finding이 미확인으로 둔 횟수를 확인하니 pipeline과 run_asr에서는 인스턴스가 프로세스당 하나라서 이미 프로세스 단위 보관과 같다. 모듈 수준 cache에는 손실 시나리오가 있다: tests/test_vad.py는 test마다 가짜 `silero_vad`를 `sys.modules`에 넣고 `calls["loads"] == 1`을 단언하므로(141-195) 전역 cache는 가짜 모델을 다음 test와 실제 모델 test로 흘린다(`load_silero_vad` 함수 identity를 key로 삼거나 fixture로 비워야 한다). 이득이 없고 위험만 남으므로 제외한다. 대안은 scripts/accent_norms.py에서 `Vad()`를 프로세스당 한 번만 만드는 국소 수정이고(stage는 불변, E0), 그 script가 실제로 쓰일 때만 의미가 있다.
- **MED-11 · keep_mp3: 임시 mp3를 통째로 복사한 뒤 임시 폴더에서 다시 읽고 지움** (`src/audioanalizer/pipeline/stages/ingest.py:54-63,110-131`): keep_mp3가 있으면 대상 폴더에 임시 이름(`.<stem>.mp3.part`)으로 바로 encode하고 decode가 끝난 뒤 `os.replace`로 최종 이름을 준다. 대상에 쓸 수 없으면 지금처럼 임시 폴더로 돌아가 KEEP_MP3_FAILED 경고를 낸다. **기각 사유**: 검증 탈락. 복사, 임시 폴더에서의 decode, 끝의 삭제는 코드와 맞다(복사는 decode 앞인 62행에서 일어난다). 손실 시나리오가 guard로 다 지워지지 않는다: (1) 지금은 kept mp3가 decode 전에 생겨 decode가 실패해도 남는데 제안은 decode 뒤의 os.replace라 실패하면 남지 않거나 .part가 남는다. (2) 대상이 OneDrive, 네트워크, 이동식 드라이브이면 encode와 decode가 그 장치 위에서 돌아 느려지고, 도중에 끊기거나 디스크가 차면 추출을 임시 폴더에서 다시 해야 한다. (3) 방금 쓴 .part를 백신이나 동기화 프로그램이 열고 있으면 Windows의 os.replace가 PermissionError로 실패해, 복사라면 성공했을 저장이 KEEP_MP3_FAILED가 된다(재시도는 줄일 뿐이다). 선택 옵션의 0.2-0.5 s를 위해 견고성을 거는 변경이므로 뺀다; hard link나 같은 volume의 rename도 임시 폴더의 ACL을 가져가 동작이 달라진다.
- **MED-17 · 같은 파일의 반복 실행을 위한 선택형 ingest 디스크 캐시(파일 stat key)** (`src/audioanalizer/pipeline/stages/ingest.py:36-107`): 기본은 끄고 환경 변수로 켜는 캐시를 둔다. key는 (절대 경로, st_size, st_mtime_ns, 코드 version, TARGET_SR)이고 값은 mono float32 `.npy`, Levels, stereo 지표, InputInfo(sha256 포함), 경고 목록이다. hit이면 ingest를 통째로 건너뛴다. **기각 사유**: 검증 탈락. 매번 전부 다시 한다는 것은 맞지만 제품의 기본 경로에는 이득이 없고, 측정된 bench 입력에서는 항목당 0.2 s 수준이다. 제안한 key는 값이 의존하는 것을 다 담지 못한다: 파일 내용(mtime이 유지된 교체는 틀린 sha256과 틀린 음성을 돌려준다), numpy / scipy / miniaudio와 Windows 코덱의 version, config(keep_mp3: hit이면 mp3가 만들어지지 않아 kept_path와 부수 효과가 사라진다)가 빠져 E1이 아니라 E3다. 가장 큰 반대 이유는 조용한 stale hit이 승인 규칙이 기대는 정확도와 시간 측정에 섞인다는 점이고, 켠 상태의 wall은 제품의 시간이 아니다. 다시 검토하려면 긴 mp4 / mp3의 ingest를 먼저 재고, key에 내용 sha256(해시 비용은 남는다)과 library version을 넣고, keep_mp3가 있으면 건너뛰게 해야 한다.

- MED-04 · downmix의 mono 합성 한 줄이 전체 길이 배열 3개를 차례로 할당 → **LME-11**에 병합(같은 변경).
- LCP-10 · 원본 파일의 sha256 을 decode 뒤에 직렬로 하지 않고 decode 옆 thread 에서 계산한다 → **MED-06**에 병합(같은 변경).
- LME-12 · 입력 파일의 sha256을 디코드와 나란히 스레드에서 계산한다 → **MED-06**에 병합(같은 변경).

## 6.4 dsp.py · audio_quality

### 6.4.1 알고리즘 분석

**[DSP] dsp · audio_quality**

**DSP / audio_quality 알고리즘 분석**

변수: T = 오디오 초, n = 16000·T 표본(분석 신호, `ctx.audio`는 float32 mono), F = 100·T 프레임(hop 10 ms), R = 음성 구간, P = Welch 조각 수, S = 화자, n_nat·ch = 원본 rate의 표본 수.

**AudioQualityStage.__call__ (audio_quality.py:120-237)**: run당 1회, 메인 프로세스의 front에서 돈다. 순서는 (1) `np.asarray(ctx.audio, float64)` 전체 사본(8n byte), (2) ingest가 넘긴 `levels`로 timeline·integrated·LRA 계산(O(10T), 누적합), (3) `dc_block`(1차 IIR, 2^20 표본 블록, O(n), 결과 8n byte), (4) `ac_level_db_track` = `rms_db_track` 2회: 각각 `frame_signal`이 `np.pad`로 전체 사본(8n byte)을 만든 뒤 8192 프레임씩 einsum(2.5n 곱셈), (5) `mask_from_spans` O(R log F), `noise_floor` percentile O(F), (6) `welch_psd_pieces` 2회(nperseg 512, 음성/배경 조각, FFT 일 O(n), 조각당 고정 overhead O(P)), bandwidth·rolloff·cliff는 257 bin 위의 누적합과 searchsorted, (7) `_dropouts` O(run 수), (8) `hum_frequency_hz`: nperseg = 4·sr = 64000의 Welch로 파일 전체를 50 % overlap으로 지난다(2n 표본분의 64000점 FFT). 모든 항이 T에 선형이고 초선형 항은 없다. 메모리는 선형 3개(x64, x_lvl, pad 임시 = 24 byte/표본)에 hum의 고정 임시 약 460 MB(8.5분 이상 파일)가 겹친다. docstring의 '메모리가 평평하다'는 true peak와 필터에만 해당한다.

**LevelMeter (dsp.py:624-767)**: ingest가 원본 rate·채널별로 블록을 push한다. `_loudness`는 K-weighting `sosfilt`(상태 유지) 후 100 ms step 에너지, O(n_nat·ch). `_true_peak`은 2 s 블록 + 64 표본 문맥을 `resample_poly`(4x, 81 tap polyphase, 입력 표본당 약 80 곱셈)로 올리고, 블록 표본 peak × gain bound가 현재 peak 이하면 건너뛴다. `_clipping`은 push마다 채널별 `bool_runs`. laptop profile 60분(모델 없이 `measure_levels` 경로): 3.78 s 중 true peak 2.58 s, loudness 0.62 s, clipping 0.41 s.

**f0_track (dsp.py:270-370)**: run당 1회(prosody, GPU run에서는 child process). F 프레임 × frame_len(파이프라인은 2.5/60 s = 667 표본)을 512 프레임 블록으로 나눠 `run_blocks`(최대 4 thread)에서 `np.fft` rfft/irfft(nfft = 2048)로 자기상관을 내고 lag 31..268만 정규화한다. O(F·nfft·log nfft). 블록당 작업 집합은 약 40 MB(spec 8.4 MB × 3, irfft 8.4 MB, 프레임 2.7 MB × 2 등)로 cache 밖이다. 끝에 k=5 `np.nanmedian` 창 필터. profile 60분: 4.4 s.

**Welch (`_welch_sum`, `_welch_block_mean`)**: 256 segment 블록 단위 2-D `scipy.fft.rfft`, O(n). 호출: audio_quality 2회(nperseg 512) + hum 1회(64000) + prosody 화자당 1회(2048). profile 60분: `_welch_sum` 누적 5.58 s(hum 1.66 s 포함), 그중 연산자 산술이 1.9 s self.

**기타**: `ema_time_aware`는 화자별 유성 프레임에 대한 Python 루프(O(F)), `mask_from_spans`는 구간당 scalar searchsorted 2회, `syllable_nuclei_frames`는 scipy `find_peaks`.

**비용 위치와 한계**: GPU quick meeting에서 audio_quality는 0.36-0.42 s(R56)이고 메인이 pyannote import를 약 4 s 기다리는 front 안에 있으며, f0는 child 안이다. 따라서 이 유닛의 시간 절감은 quick suite의 wall에는 거의 나타나지 않고, 긴 파일·CPU-only·model-free 모드의 분당 비용과 peak RAM에서 나타난다. 아래 추정의 절대값은 대부분 laptop cProfile(1회, 합성음, 측정 필요) 기준이다.

### 6.4.2 후보 요약표

| ID | 제목 | 상태 | 영향 | 정확성 | 공수 | 우선순위 | 기대 효과 |
|---|---|---|---|---|---|---|---|
| DSP-01 | hum_frequency_hz의 64000점 Welch가 131 MB 배열 여러 개를 만들고 32001 bin 전부를 후처리한다 (읽는 것은 35-75 Hz의 … | 채택 후보 | A | E1 | S | P0 | 임시 메모리는 fr + fr*window + spec이 겹치는 393 MB(임시 재사용이 없으면 458 MB)이고, bin 제한만으로는 이 세 배열이 그대로라 메모리는 행 분할(m = 32: 약 49 MB)이 있어야 준다. 시간은 FFT 뒤 65 M… |
| DSP-02 | frame_signal의 np.pad가 level/f0 track 호출마다 전체 파일 float64 사본을 만든다 (audio_quality 2회, prosod… | 채택 후보 | A | E1 | S | P0 | 호출마다 8n byte 임시가 사라진다(5분 38 MB, 60분 461 MB, 100분 768 MB): prosody child의 peak는 hum이 없을 때 28n -> 20n byte로 바로 내려가고(quick meeting은 5289 MB 중 … |
| DSP-03 | LevelMeter._true_peak: 2 s 블록 단위 건너뛰기를 sub-window 단위로 좁히고 FIR 설계를 한 번만 한다 | 채택 후보 | A | E1 | M | P0 | true peak 2.58 s/60분(16 kHz mono, laptop profile) 가운데 처리 비율 5-15 %(미측정)를 빼고 약 2.0-2.3 s/오디오 시간, 원본 rate x 채널에 비례(48 kHz stereo 약 12-14 s)한다… |
| DSP-04 | audio_quality가 전체 파일 float64 사본 x와 x_lvl을 단계 끝까지 붙잡는다 (float32 원본을 블록별로 변환하면 x64가 필요 없다) | 채택 후보 | A | E1 | M | P0 | 단계 안의 임시 메모리 산술은 맞다(60분 = 57.6M 표본 x 8 byte = 461 MB씩). 다만 quick suite의 peak RAM(2263-5289 MB)은 모델이 올라간 STT/DiCoW 구간에서 나므로 측정된 여섯 항목에서는 0 M… |
| LME-01 | frame_signal의 전체 길이 np.pad 제거와 x, x_lvl 조기 해제로 prosody/audio_quality의 float64 피크를 배열 2개로 … | 채택 후보 | A | E1 | M | P0 | 이득의 대부분인 pad 사본 제거 (1)은 DSP-02와 같은 변경이다. 고유분인 (2)는 hum이 검출된 파일에서만 child peak를 배열 3개에서 2개로 낮춘다(-8n byte, 100분 -768 MB): hum이 없으면 raw/intensi… |
| DSP-05 | f0_track이 에너지 gate 아래라 유성이 될 수 없는 프레임에도 NCCF를 계산한다 | 채택 후보 | B | E1 | S | P1 | f0_track 4.4 s/60분(laptop, 1 thread, profiler)에 gate 아래 비율 g(회의 0.2-0.4 추정, 미측정)를 곱해 0.9-1.8 s/오디오 시간의 CPU다. 4 thread에서는 wall 0.3-0.6 s이고, … |
| DSP-07 | _nan_median_filter가 np.nanmedian(axis=1)의 masked-array 경로를 타고, 전부 NaN인 창마다 warning 호출이 일어… | 채택 후보 | B | E1 | S | P1 | 60분은 36만 프레임이고 all-NaN 창이 40-60 %면 warn 호출 15만-20만 회 × 1-2 µs = 0.2-0.4 s에 masked median 약 0.1 s가 더해져 CPU 0.2-0.5 s/오디오 시간이다. quick meeting… |
| DSP-08 | audio_quality의 hum 검출은 x만 필요하다: dc_block / level track / Welch 옆 thread로 옮긴다 | 채택 후보 | B | E0 | S | P1 | quick meeting의 0.1 s는 wall로는 0이다: front가 pyannote 대기(약 3.8 s)에 묶여 있어 main 시간을 줄여도 대기가 늘 뿐이다. 긴 파일에서는 hum 1.66 s/60분(laptop profile, 1799 se… |
| DSP-09 | _welch_sum의 블록은 서로 독립이다: run_blocks로 계산하고 블록 순서대로 누적한다 | 채택 후보 | B | E0 | S | P1 | quick suite에서는 0이다: 5분 파일의 hum Welch는 149 segment로 블록 1개이고, audio_quality 조각(nperseg 512)은 4.1 s보다 긴 조각만 블록이 2개 이상이다(60분 profile: _welch_su… |
| LCP-06 | audio_quality 를 `_Beside` thread 로 돌려 diarization 과 language ID 옆에 둔다 (prosody child 시작 전… | 채택 후보 | B | E0 | S | P1 | quick suite는 0 s로 본다: meeting의 Diarization 7.59 s 중 pyannote 실행은 3.76-3.81 s이고 나머지 약 3.8 s가 import/load 대기라, main에서 0.42 s를 빼도 그 대기가 그만큼 늘 … |
| DSP-10 | _F0_BLOCK_FRAMES = 512는 nfft 2048에서 cache 크기가 아니다 (블록당 약 40 MB): 블록 크기 재측정 | 채택 후보 | C | E1 | XS | P2 | 확인 불가(측정 없음): 블록당 약 40-45 MB 임시 배열(spec, conj, 곱, irfft 각 8.4 MB)의 할당과 page fault가 블록 6.3 ms 중 1-2 ms라고 보면 f0_track의 10-25 %(60분에 0.4-1.1 s… |
| DSP-11 | LevelMeter의 push당 고정 일: clipping이 없는 블록의 bool_runs, 2 s 블록 전체를 복사하는 _tp_left, mono의 sum(a… | 채택 후보 | C | E1 | XS | P2 | profile 60분에서 _clipping 0.411 s 중 bool_runs 몫 약 0.28 s가 clipping 없는 블록에서 사라지고(hot.any() 55회는 2 ms), 나머지 세 항목은 합쳐 0.05-0.15 s다: 약 0.3-0.4 s/… |
| DSP-12 | Welch의 조각당·블록당 군더더기: 조각마다 rfftfreq와 float64 변환, window 곱의 새 배열, 블록마다의 2배 pass | 채택 후보 | C | E1 | XS | P2 | 조각당 rfftfreq / zeros / 변환은 1859회에 약 0.03 s이고, 꽉 찬 블록당 4.2 MB와 2.1 MB 임시 하나씩과 2배 pass가 준다: _welch_block_mean self 1.91 s 중 0.2-0.4 s/오디오 시간으… |
| DSP-13 | ema_time_aware의 프레임별 Python 루프가 numpy scalar와 np.isfinite를 쓴다 | 채택 후보 | C | E1 | XS | P2 | profile 60분에서 _affect 전체가 0.421 s(self 0.119)라 ema_time_aware는 0.30 s를 넘을 수 없고 목록(0.082 s까지)에 나오지 않는다: 절감은 0.05-0.2 s/오디오 시간으로 본다. GPU 경로에서… |
| DSP-14 | f0_track 블록 안의 fancy index 두 번을 slice로 바꾼다 | 채택 후보 | C | E0 | XS | P2 | 블록당 512x238 gather 2회(약 0.2-0.5 ms)가 사라지나 역순 view 곱은 SIMD 경로를 못 타 일부 상쇄된다: 60분 704 블록에서 0.05-0.3 s(단일 thread)로 본다. quick meeting에서는 prosody… |
| DSP-15 | mask_from_spans의 구간당 scalar searchsorted와 is_digital_silence 중복 계산 | 채택 후보 | C | E1 | XS | P2 | 구간당 scalar searchsorted 2회(약 3 µs씩)가 없어져 D = 2000인 긴 meeting에서 0.01-0.02 s이고, is_digital_silence 재사용은 60분에 36만 원소 비교 한 번(0.2 ms 안팎)이다. quic… |
| DSP-06 | f0_track의 nfft가 2·frame_len 기준이라 파이프라인 프레임(667)에서 2048이다: 읽는 lag(<= 268)에는 1024로 충분하다 [E2] | 조건부(E3) | C | E2 | S | X | FFT 길이 절반으로 블록 CPU의 30 % 안팎(약 1 s/오디오 시간, 1 thread 기준)은 타당하나 wall로는 거의 0이다: GPU 실행에서 prosody는 child 안이고, inline 실행에서도 `_whole_file_tracks`는… |
| LXS-02 | frame_signal이 호출마다 전체 파일 float64 패딩 사본을 만든다: 런당 7회, prosody 204행과 207행은 같은 프레이밍 | 중복 | B | E1 | S | - | (b)는 rms 호출 6회의 8n byte 사본을 없애 DSP-02와 같은 효과를 내지만 f0_track의 사본 하나는 남는다. (a)는 사본 1개(5분 38 MB, 100분 768 MB)의 할당과 복사 한 번(5분 10-20 ms)만 줄인다. wa… |
| LME-15 | LevelMeter._true_peak가 PAD 프레임을 남기려고 블록 전체를 연결 복사한다 | 중복 | C | E0 | XS | - | 2 s 블록 하나(16 kHz mono 256 KB, 48 kHz stereo 1.5 MB)의 memcpy가 줄 뿐이다: 1800 블록에 약 0.05 s/오디오 시간(48 kHz stereo 약 0.3 s). 메모리 이득은 없다: 738행의 rest… |

상태별: 채택 후보 16, 조건부(E3) 1, 중복 2 (합계 19)

### 6.4.3 채택 후보 상세 (영향 S · A · B)

#### DSP-01 · hum_frequency_hz의 64000점 Welch가 131 MB 배열 여러 개를 만들고 32001 bin 전부를 후처리한다 (읽는 것은 35-75 Hz의 161 bin)
- **등급**: 영향 A · 정확성 E1 · 공수 S · 우선순위 P0 · 분류 memory-ram · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/dsp.py:1141-1157; src/audioanalizer/dsp.py:977-1009; src/audioanalizer/dsp.py:62; src/audioanalizer/pipeline/stages/audio_quality.py:218`
- **현재 동작**: `welch_psd(x, sr, nperseg=4 * sr)`는 nperseg 64000, step 32000이고 `_WELCH_BLOCK_SEGMENTS = 256`은 nperseg와 무관한 segment 수다. 그래서 514 s 이상 파일에서는 블록마다 `fr`(256×64000 float64 = 131 MB), `fr * window`(131 MB), `spec`(131 MB), `spec.real**2`, `spec.imag**2`, `p`, `ascontiguousarray(p.T)`(각 65 MB)를 새로 할당하고 동시 최대 약 458 MB가 된다. 5분 meeting(149 segment)에서도 약 266 MB다. `_peak_excess_db`가 읽는 것은 후보 50/60 Hz ±15 Hz, 즉 bin 140..300뿐이다. profile 60분에서 1.66 s로 audio_quality의 자체 작업 중 가장 큰 단일 항이다.
- **제안**: `_welch_sum`에 내부 인자 `bins=slice(lo, hi)`를 더해 FFT 뒤의 일(|X|^2, 2배, 전치 평균, 누적)을 그 bin에만 한다: `hum_frequency_hz`는 [min(candidates)-15, max(candidates)+15] Hz를 덮는 slice와 같은 범위의 f를 쓴다. 추가로 nperseg가 큰 경우 한 블록의 k개 행을 m행씩(8의 배수, m·nperseg <= 2^21 원소, 64000이면 m = 32) 나눠 같은 단계(행 평균 제거, window 곱, `sfft.rfft`)를 돌리고 k×(hi-lo) 배열 `p`의 해당 행에 채운 뒤, 지금과 같은 `ascontiguousarray(p.T).mean(axis=-1) * k`로 합친다. nperseg <= 8192에서는 m = 256으로 지금과 같다.
- **기대 효과**: 임시 메모리는 fr + fr*window + spec이 겹치는 393 MB(임시 재사용이 없으면 458 MB)이고, bin 제한만으로는 이 세 배열이 그대로라 메모리는 행 분할(m = 32: 약 49 MB)이 있어야 준다. 시간은 FFT 뒤 65 MB짜리 pass 5-6개가 없어져 hum 1.66 s/60분의 30-40 %(0.5-0.7 s/오디오 시간)로 본다. quick suite의 wall은 front 대기 안이라 0이고, 약 8.5-55분 파일에서는 hum 시점(20n + 약 0.4 GB)이 audio_quality 단계 peak라 그만큼 내려간다. (분석가 원추정: 임시 메모리 약 458 MB -> 약 50 MB(8.5분 이상 파일), 5분 meeting 266 MB -> 약 50 MB. 시간은 측정 필요: 32001 bin 후처리 4 pass와 65-131 MB 신규 할당이 사라지므로 1.66 s/60분의 40-60 %(0.7-1.0 s/오디오 시간, laptop profile 기준)로 추정한다. GPU quick meeting의 wall은 front 대기 안이라 0에 가깝다.; 근거 유형: 정적 추정)
- **무손실 근거**: 남는 bin의 값은 같은 행의 같은 FFT 출력에서 같은 연산으로 나오고, 주파수별 평균은 같은 k개 값을 같은 순서로 pairwise 합산한다. 행을 SIMD 폭의 배수(8)로 나누면 pocketfft가 각 행을 지금과 같은 경로(벡터 묶음 / 블록 끝의 scalar 나머지)로 처리한다는 가정이 필요하며 이는 test로 증명해야 한다. 증명이 실패하면 bin 제한만 적용한다(FFT 호출이 그대로라 가정이 필요 없다).
- **잃을 수 있는 것**: 행 분할의 bit 동일성은 pypocketfft의 행 묶음 방식에 의존한다(R55가 1-D와 2-D rfft의 마지막 bit 차이를 기록). 프로세스 peak RAM이 다른 단계에서 정해지면 peak 수치에는 보이지 않는다. 그 밖의 손실은 없다.
- **검증 방법**: tests/test_speed_equivalence.py에 현재 `_welch_sum`을 reference로 두고 k = 1..300(8의 배수가 아닌 값 포함), nperseg 64000/16000에서 `array_equal(total[lo:hi])`와 `hum_frequency_hz` 결과 동일을 확인한다. tracemalloc으로 60분 신호의 peak를, 타이머로 hum 구간을 잰다.
- **선행 기록**: R55 (블록 Welch 채택), R56 (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 수치는 맞다(64000점, 블록당 131 MB 배열, 읽는 bin 140..300). bin 제한은 남는 bin마다 같은 FFT 출력에 같은 원소별 연산을 하고 (bin, k) 연속 배열의 행별 pairwise 평균도 같은 k개 값이라 사실상 구성상 동일이다. guard: f는 같은 rfftfreq 배열의 slice여야 하고(경계 비교 f >= fc-1 등이 같은 값으로 이뤄지게), 2배 규칙은 전역 index 기준(DC, Nyquist 제외)으로 적용하며, slice는 모든 candidate의 ±15 Hz를 포함하는 superset이어야 한다. 행 분할의 bit 동일성은 FFT library가 행을 SIMD 묶음과 scalar 나머지로 처리하는 방식에 달려 있고(R55가 1-D와 2-D rfft의 마지막 bit 차이를 기록), pyproject가 scipy>=1.12를 허용하므로 설치된 버전에서 k = 1..300 array_equal로 증명되지 않으면 bin 제한만 적용한다. 프로세스 peak RAM은 GPU 실행에서는 모델 단계가 정하므로 효과는 model-free와 긴 파일에서 tracemalloc으로 먼저 잰다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 없을 것으로 예상(테스트 필요). 독립 추정: 메모리: 60분(1799 segment, 블록 256행)의 동시 임시는 fr 131 MB + fr*window 131 MB + spec 131 MB = 393 MB이고(256 x 64000 x 8 byte, spec은 256 x 32001 x 16 byte), FFT 뒤에도 fr + spec + 제곱 배열 2개(65 MB씩)로 393 MB다. 제안의 458 MB는 과대다. bin 제한만으로는 rfft 시점의 393 MB가 그대로이고, m = 32 행 분할까지 해야 3 x 16.4 MB + p(k x 161 x 8 byte = 0.3 MB) = 약 49 MB가 된다. 5분(149 segment)은 3 x 76 MB = 229 MB -> 약 49 MB다. 시간: 1.66 s/60분 중 FFT 뒤의 65 MB짜리 pass 5-6개와 블록당 196-262 MB의 새 page 할당이 없어져 25-40 %, 즉 0.4-0.65 s/오디오 시간(laptop cProfile 기준)으로 본다. quick suite 여섯 항목은 wall 0 s, peak RAM 0 MB다(front의 pyannote 대기 안이고 peak는 STT/DiCoW 구간에서 난다). 가장 강한 반론: '458 -> 50 MB'는 행 분할에만 달려 있고 bin 제한만으로는 시간만 준다. bin 제한은 남는 bin에 같은 원소별 연산(제곱, 덧셈, x2: ufunc 사이에 결합 없음)과 같은 k개 값의 행별 pairwise 평균을 하므로 사실상 구성상 동일이다. 행 분할은 scipy 1.18의 FFT(laptop profile에 pyduccfft로 나온다)가 행을 vector 폭씩 묶고 나머지를 좁은 vector나 scalar로 처리하는 내부에 의존한다: m이 8의 배수면 각 행이 같은 경로를 탄다는 것은 추론이고 설치본에서 확인하지 못했으므로, MSI의 scipy에서 k = 1..300, nperseg 64000 / 16000 / 홀수 길이의 array_equal을 통과할 때만 넣고 실패하면 bin 제한만 넣는다. guard: slice는 같은 rfftfreq 배열에서 core와 ring mask의 최소..최대 index로 잡은 superset으로 하고, lo >= 1이고 hi가 Nyquist 미만이 아니면 전체 경로로 돌아간다(1-4 s 파일은 nperseg = len(x)라 홀수 길이가 나온다). 재사용 buffer는 호출의 지역 변수로만 둔다: prosody의 _piece_measures thread들이 _welch_sum을 동시에 부른다. bins=None 기본 경로(60분에 1859회 호출)는 바꾸지 않는다. R55의 블록 구조와 충돌하지 않으며, GPU 실행의 wall 이득은 주장할 수 없다.

#### DSP-02 · frame_signal의 np.pad가 level/f0 track 호출마다 전체 파일 float64 사본을 만든다 (audio_quality 2회, prosody 5회)
- **등급**: 영향 A · 정확성 E1 · 공수 S · 우선순위 P0 · 분류 memory-ram · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/dsp.py:134-141; src/audioanalizer/dsp.py:151-157; src/audioanalizer/dsp.py:312-333; src/audioanalizer/pipeline/stages/audio_quality.py:150; src/audioanalizer/pipeline/stages/prosody.py:203-204; src/audioanalizer/pipeline/stages/prosody.py:207-217`
- **현재 동작**: `xp = np.pad(x, (pad, pad + frame_len))`가 양 끝 몇 프레임의 0 채움을 위해 전체 신호를 복사한다(8 byte/표본 = 오디오 1분당 7.68 MB, 60분 461 MB, 100분 768 MB). `rms_db_track`은 audio_quality에서 2회, prosody `_whole_file_tracks`에서 4회(203, 204, 217의 2회) 호출되고 `f0_track`도 한 번 더 만들어 NCCF 내내 붙잡는다. audio_quality의 단계 peak는 float32 원본 + x64 + x_lvl + pad = 28 byte/표본이다. einsum 자체는 2.5n 곱셈으로 싸서 복사와 page fault가 이 함수 비용의 큰 부분으로 보인다.
- **제안**: 내부 helper `_frame_blocks(x, frame_len, hop, block)`을 둔다: `i*hop - pad >= 0`이고 `i*hop - pad + frame_len <= len(x)`인 내부 프레임은 `sliding_window_view(x, frame_len)[i0*hop - pad :: hop]`에서 사본 없이 읽고, 앞쪽 ceil(pad/hop)개와 뒤쪽 몇 개의 가장자리 프레임만 0으로 채운 작은 버퍼(각 2·frame_len + hop 표본 이하)에서 만든다. `rms_db_track`의 8192 프레임 chunk와 `f0_track.block`의 512 프레임 블록이 이 helper로 프레임을 받는다. `frame_signal`의 공개 동작과 `times`는 그대로 둔다.
- **기대 효과**: 호출마다 8n byte 임시가 사라진다(5분 38 MB, 60분 461 MB, 100분 768 MB): prosody child의 peak는 hum이 없을 때 28n -> 20n byte로 바로 내려가고(quick meeting은 5289 MB 중 -38 MB, 40분 이상 파일은 -300 MB 이상), audio_quality 단계 peak는 약 55분 이하 파일에서 hum 시점(20n + 약 0.4 GB)이 정하므로 DSP-01 없이는 변하지 않는다. 시간은 CPU 0.7-1.4 s/오디오 시간이 타당하나 wall은 audio_quality의 2회분(0.2-0.4 s/시간)뿐이다: prosody의 5회는 child 안이거나 voice-quality thread 뒤에 숨는다. (분석가 원추정: 호출마다 8n byte 임시 제거: 60분 461 MB, 100분 768 MB, audio_quality 단계 peak 28 -> 20 byte/표본(-29 %). 시간은 측정 필요: 461 MB 할당 + 복사를 호출당 0.1-0.2 s로 보면 7회에 0.7-1.4 s/오디오 시간이다.; 근거 유형: 정적 추정)
- **무손실 근거**: 모든 프레임이 같은 값들을 같은 순서로 담으므로 프레임별 einsum과 NCCF는 같은 연산이다. 가장자리 프레임의 0도 같은 위치에 있다. test로 bit 동일을 증명한다.
- **잃을 수 있는 것**: 가장자리 index 계산 실수 가능성(길이 0, frame보다 짧은 신호, hop의 배수가 아닌 길이). 출력·정확도·속도·이식성 손실은 없다.
- **검증 방법**: 현재 `rms_db_track`, `f0_track`을 reference로 두고 길이 0, 1, frame_len-1, frame_len, hop 배수 ±1, 9 s 신호에서 `array_equal`(f0는 equal_nan)을 확인한다. tracemalloc peak < x.nbytes 조건을 test_dsp.py:154 방식으로 추가한다.
- **선행 기록**: R134 (f0 블록, rms 전달 채택), R56 (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 7회 호출과 크기 계산은 맞고, registry에 이 메모리 각도는 없다(peak RAM 지표는 main + child의 합이라 child 감소가 수치에 잡힌다). 손실 후보는 정렬뿐이다: 지금은 hop 160 표본이 1280 byte라 모든 행이 xp의 base와 같은 정렬이지만 x에서 직접 읽으면 pad만큼 어긋난다. einsum과 pairwise sum의 누산 순서가 정렬에 의존하지 않는다고 기대하지만 설치된 numpy에서 array_equal로 증명해야 한다(pyproject는 numpy>=1.26). guard: 가장자리 블록도 작은 0 채움 버퍼의 sliding_window_view로 만들어 stride를 (hop*8, 8)로 같게 유지하고, frame_signal의 공개 동작과 times, n_frames = 1 + len(x)//hop은 그대로 둔다. test는 길이 0, 1, frame_len 미만, hop 배수 ±1과 tracemalloc peak < x.nbytes이며, test_speed_equivalence.py:234의 기존 reference가 frame_signal을 쓰므로 f0 쪽 대조는 그대로 쓸 수 있다. LXS-02와 LME-01의 (1)이 같은 변경이므로 이 항목을 기준으로 합친다.
- **2차 의견(손실 사냥·레드팀)**: 성립 · 가드 조건부 허용 · 손실 없을 것으로 예상(테스트 필요). 독립 추정: np.pad 한 번이 8n byte 사본이다(5분 4.8M 표본 38 MB, 60분 461 MB, 100분 768 MB). 동시에 사는 pad 사본은 항상 1개이므로 peak는 audio_quality 28n -> 20n byte, prosody child 28n -> 20n(hum이 있으면 36n -> 28n)이다. 시간: 461 MB의 memcpy와 새 page가 호출당 약 0.1-0.2 s, 7회에 CPU 0.7-1.4 s/오디오 시간이나, wall로는 audio_quality의 2회(0.2-0.4 s/시간, model-free와 CPU 모드에서만 보인다)뿐이고 prosody의 5회는 child 안에서 voice-quality thread(60분 profile 23.5 s) 뒤에 숨는다. quick suite는 wall 0 s이고, peak RAM은 child가 지표에 합산될 때 최대 -38 MB(5289 MB의 0.7 %)다: 합산 여부는 bench 코드에서 찾지 못했다(확인 불가). 반론을 세우기 어려운 항목이다: src에서 frame_signal을 쓰는 곳은 rms_db_track과 f0_track뿐이고 프레임의 값, 모양, stride (hop*8, 8)이 같다. 유일한 차이는 행 시작 주소의 정렬이다: 25 ms 프레임은 pad 200 표본 = 1600 byte라 32 byte 정렬이 유지되지만 f0 창 667 표본은 pad 333 표본 = 2664 byte라 어긋난다. numpy의 einsum sum-of-products와 pairwise 합은 정렬에 따라 load 명령만 바뀌고 누산 구조는 같다고 알고 있으나 설치본에서 확인하지 못했으므로, MSI의 numpy에서 667 표본 창을 포함한 array_equal test가 필수다(pyproject는 numpy>=1.26). 손실 시나리오: len(x) < frame_len이면 sliding_window_view(x, frame_len)가 실패하므로 짧은 입력은 기존 pad 경로로 보낸다. 가장자리와 내부 프레임이 섞인 chunk를 이어 붙여 복사하면 이득이 사라지므로 rms는 sub-chunk로 나눠 쓰고 f0 블록(512행, 2.7 MB)만 복사한다. helper는 공유 상태가 없는 순수 함수여야 한다(f0 블록은 run_blocks thread에서 돈다). R134와 test_speed_equivalence.py:234의 reference는 그대로 유효하고, GPU 실행의 wall 이득은 0이므로 메모리 항목으로만 계획에 넣는다.
- **동일 제안(병합됨)**: LXS-02

#### DSP-03 · LevelMeter._true_peak: 2 s 블록 단위 건너뛰기를 sub-window 단위로 좁히고 FIR 설계를 한 번만 한다
- **등급**: 영향 A · 정확성 E1 · 공수 M · 우선순위 P0 · 분류 redundant-work · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/dsp.py:727-739; src/audioanalizer/dsp.py:598-609; src/audioanalizer/pipeline/stages/ingest.py:50-70; src/audioanalizer/media.py:234-244`
- **현재 동작**: `if float(np.abs(seg).max(initial=0.0)) * self._tp_bound > self._peak:`가 참이면 2 s 블록 전체(32000 프레임 + 128 문맥)를 `resample_poly`한다. bound는 phase별 |tap| 합의 최대라서 2를 넘는 것으로 추정되므로(측정 필요), 블록 안에 현재 peak의 절반쯤 되는 표본이 하나만 있어도 전체를 올린다. profile 60분(16 kHz mono)에서 1800 블록이 모두 처리되어 2.58 s(resample_poly 2016회, 호출당 1.56 ms, 입력 표본당 48 ns)이고, 호출마다 firwin + Kaiser 설계를 다시 한다. ingest에서는 원본 rate·채널 수만큼 는다(48 kHz stereo는 6배).
- **제안**: own 구간을 c = 1024 프레임 sub-window로 나누고, 이미 계산하는 `np.abs(seg)`에서 각 sub-window의 문맥 포함(±_TRUE_PEAK_PAD) 최대값 m_j를 구한다. 가장 큰 sub-window를 먼저 처리해 `self._peak`를 올린 뒤 `m_j * self._tp_bound > self._peak`인 것만 인접한 것끼리 run으로 묶어 `seg[run_start - 64 : run_end + 64]`를 resample하고 own 부분의 max로 갱신한다. 선택 비율이 절반을 넘으면 지금처럼 블록 전체를 한 번에 처리한다. tap은 `signal.firwin(2 * 10 * oversample + 1, 1 / oversample, window=('kaiser', 5.0))`를 oversample별로 한 번 만들어 `resample_poly(..., window=h)`로 넘긴다.
- **기대 효과**: true peak 2.58 s/60분(16 kHz mono, laptop profile) 가운데 처리 비율 5-15 %(미측정)를 빼고 약 2.0-2.3 s/오디오 시간, 원본 rate x 채널에 비례(48 kHz stereo 약 12-14 s)한다. quick meeting의 0.2 s는 front의 pyannote 대기(약 4 s) 뒤에 숨어 wall 0이고, model-free와 긴 고rate 파일(ingest가 그 대기를 넘는 경우)에서만 wall로 나온다. (분석가 원추정: profile 기준 true peak 2.58 s/60분(16 kHz mono) 중 처리되는 표본 비율만큼 남는다. 실제 음성에서 64 ms 창이 파일 peak의 약 -7 dB 안에 드는 비율을 5-15 %로 보면 약 2 s/오디오 시간, 48 kHz stereo는 그 6배다. 처리 비율은 측정 필요. quick meeting은 최대 0.2 s이나 front 대기 안이라 wall에는 거의 안 보인다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 건너뛴 sub-window의 모든 출력은 |y| <= m_j·bound <= 이미 달성된 `self._peak`이므로 최종 max가 변하지 않는다. 처리한 출력은 upfirdn이 출력마다 같은 tap을 같은 순서로 더하고 문맥 64 표본이 필터 도달 범위(약 11 표본)보다 길어서 블록 전체 resample과 같은 값이다(현재 블록 경계가 이미 쓰는 성질). 넘긴 tap은 내부 설계와 같은 식이다.
- **잃을 수 있는 것**: sub-window run이 많고 잘게 흩어진 신호(일정 진폭의 합성음)에서는 호출 overhead로 느려질 수 있어 '절반 초과 시 블록 전체' 분기가 필요하다. tap 재현은 scipy의 기본 window와 half_len = 10·max(up, down)에 의존하므로 test로 고정한다.
- **검증 방법**: 현재 `_true_peak`을 reference로 두고 `self._peak` float 동일을 확인한다: 잡음, sub-window 경계에 걸친 inter-sample peak, 무음, 2채널, push 크기 여러 가지. `array_equal(resample_poly(x, 4, 1), resample_poly(x, 4, 1, window=h))`. EN2002b-5m과 48 kHz stereo 파일에서 처리 비율과 ingest 시간을 잰다.
- **선행 기록**: R56 (guard test_dsp.py:154). gain bound에 의한 블록 건너뛰기는 코드에 이미 있다 (검증: 일부 선행)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 실제 파이프라인에서 이 비용은 audio_quality가 아니라 ingest(파일의 원래 rate, 1-2 채널)에서 나고 audio_quality는 ctx.extras['levels']를 읽는다(profile은 ingest 없이 measure_levels fallback을 잰 것). bound 논리는 맞다: 필터 도달 범위(약 11 표본)가 문맥 64보다 짧아 처리한 출력은 블록 전체 resample과 같은 항을 같은 순서로 더한다. 손실 시나리오 1: float WAV의 NaN / inf: 지금은 블록 max가 NaN이면 블록 전체를 건너뛰고 inf면 블록 max가 NaN이 되어 무시되는데, sub-window로 나누면 깨끗한 구간의 peak가 반영되어 true_peak_dbtp가 달라진다: 바깥 gate를 그대로 두고 블록 max가 유한할 때만 sub-window 경로를 쓴다. 손실 시나리오 2(속도): limiter가 걸린 방송 음성이나 일정 진폭 신호는 선택 비율이 높아 먼저 처리한 sub-window가 낭비되고 잘게 흩어진 run은 호출 overhead로 지금보다 느려진다: run 수와 선택 비율의 비용 기준으로 블록 전체 경로로 돌아가고 그런 파일로 A/B를 한다. tap 전달은 scipy의 기본 설계에 묶이므로 시작할 때 impulse 응답을 기본 호출과 array_equal로 비교해 다르면 기본 window로 돌아가는 runtime guard를 둔다. test: `_peak` float 동일(무작위 push 크기, 1-2 채널, sub-window 경계의 peak, 64 프레임보다 짧은 파일, NaN 포함).
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 가능. 독립 추정: profile 60분(16 kHz mono): _true_peak 2.58 s = self 0.38 s + resample_poly 약 2.2 s(1800회)다. resample_poly 전체 2016회는 cum 3.14 s, kernel(apply_filter) 2.15 s이므로 호출당 kernel 1.07 ms, kernel 밖(firwin 설계 포함)이 약 0.5 ms다(cProfile 포함). 새 경로는 블록당 sub-window max 약 0.05 ms + run당 overhead 약 0.08 ms(firwin 없음) + 선택 비율 x 1.07 ms다. 선택 10 % / 3 run이면 약 0.4 ms, 30 % / 8 run이면 약 1.0 ms, 과반이면 블록 전체 약 1.2 ms다. 따라서 0.6-1.8 s/오디오 시간(16 kHz mono)이고, 그 중 firwin을 한 번만 설계하는 몫 0.2-0.5 s가 선택 비율과 무관하게 확실하다. 48 kHz stereo는 kernel 몫만 6배다. bound는 half-sample phase의 |tap| 합으로 1.7-2.7로 추정한다(건너뛰는 기준 -4.6~-8.7 dB, 측정 필요). quick suite는 wall 0 s다(5분 meeting 150 블록 x 1.5 ms = 0.23 s, front 대기 안). 가장 강한 반론: 이득의 전제는 처리 비율이 아니라 호출 overhead다. resample_poly가 kernel 밖에서 호출당 약 0.5 ms를 쓰므로 firwin을 한 번만 설계하는 부분이 빠지면 run이 4-5개만 되어도 지금보다 느려진다: tap 전달을 필수 선행 조건으로 묶는다. 제안대로 가장 큰 sub-window를 먼저 처리한 뒤 과반이면 블록 전체로 가면 그 한 번이 낭비되므로, 경로 선택은 resample 전에 블록의 표본 peak로 예측한다(어느 경로든 결과가 같아 속도만 정하는 결정이다). 출력 손실 시나리오: miniaudio가 FLOAT32로 decode하므로(media.py:287) float WAV의 NaN / inf가 meter에 닿는다. 지금은 NaN이 든 블록 전체가 건너뛰어지는데 sub-window로 나누면 같은 블록의 깨끗한 구간이 peak를 올려 true_peak_dbtp가 바뀐다: 블록 max가 유한하지 않으면 지금 코드를 그대로 실행한다. 정확성 논리는 성립한다(건너뛴 출력 <= m_j x bound <= 이미 얻은 peak; 내부 출력은 문맥 64 표본이 도달 범위 약 10.5 표본보다 길어 같은 tap을 같은 순서로 더한다: guard test_dsp.py:154와 같은 성질). tap 재현은 scipy 내부 설계(half_len = 10 x up, Kaiser 5.0, 내부의 h *= up)에 묶이므로 impulse 응답 array_equal을 test와 runtime guard로 두고 다르면 기본 호출로 돌아간다. test: _peak float 동일(1-2 채널, 무작위 push 크기, sub-window 경계의 peak, 64 프레임 미만 final, 일정 진폭 tone, limiter 음성, NaN / inf)과 그 파일들의 ingest 시간 A/B.

#### DSP-04 · audio_quality가 전체 파일 float64 사본 x와 x_lvl을 단계 끝까지 붙잡는다 (float32 원본을 블록별로 변환하면 x64가 필요 없다)
- **등급**: 영향 A · 정확성 E1 · 공수 M · 우선순위 P0 · 분류 memory-ram · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/audio_quality.py:122,149-150,172-183,218; src/audioanalizer/dsp.py:134-141 (frame_signal의 float64 변환과 np.pad), 192-202 (dc_block), 1018 (welch_psd), 1150 (hum_frequency_hz); float32 원본은 src/audioanalizer/media.py:108, src/audioanalizer/pipeline/base.py:105`
- **현재 동작**: `x = np.asarray(ctx.audio, dtype=np.float64)`는 float32 원본(media.py:108)의 8 byte/표본 사본을 길이 검사 전에 만들고 함수 끝까지 유지한다. `x_lvl`(8 byte/표본)은 183행의 Welch 뒤로 쓰이지 않지만 hum 검출(218행, 임시 약 460 MB) 동안 살아 있다. 60분 파일에서 x64 461 MB + x_lvl 461 MB다.
- **제안**: (a) 183행 뒤에 `del x_lvl`을 넣는다. (b) x64를 없앤다: `dc_block`은 평균만 임시 float64 변환으로 구해(`float(np.asarray(x, np.float64).mean())`, 직후 해제) 같은 값을 얻고 2^20 표본 블록마다 `x[s:s+B].astype(np.float64) - mean`을 쓴다. `rms_db_track`은 chunk가 덮는 표본 범위만, hum의 Welch는 행 묶음만 float64로 변환한다. float32 -> float64 변환은 정확하므로 원소별 연산이 같다.
- **기대 효과**: 단계 안의 임시 메모리 산술은 맞다(60분 = 57.6M 표본 x 8 byte = 461 MB씩). 다만 quick suite의 peak RAM(2263-5289 MB)은 모델이 올라간 STT/DiCoW 구간에서 나므로 측정된 여섯 항목에서는 0 MB이고, 이득은 긴 파일과 model-free처럼 이 단계가 process peak인 경우에만 생기며 그 여부는 측정된 적이 없다. (분석가 원추정: (a) hum 시점 -8 byte/표본(60분 461 MB). (b) 단계 peak를 20 -> 12 byte/표본으로(DSP-02 적용 뒤 기준, 60분 -461 MB, 100분 -768 MB). (b)는 변환 pass가 늘어 0.1-0.3 s/오디오 시간 느려질 수 있다: 측정 필요.; 근거 유형: 정적 추정)
- **무손실 근거**: (a)는 수명만 바뀌는 E0다. (b)는 평균이 같은 float64 배열 내용에 대한 같은 reduce이고 나머지는 원소별 변환 뒤 같은 연산이라 bit 동일이 기대되며 test로 증명한다.
- **잃을 수 있는 것**: (b)는 변환이 여러 번 일어나 시간 규칙(어느 항목도 느려지지 않음)에 걸릴 수 있으므로 DSP-01, DSP-02와 묶어 측정해야 한다. 평균을 `x.mean(dtype=np.float64)`로 바꾸면 buffered 합산 순서가 달라져 E2가 되므로 쓰지 않는다.
- **검증 방법**: float32 입력에 대해 현재 경로(x64 선행)와 새 경로의 `dc_block`, `rms_db_track`, `hum_frequency_hz` 출력 `array_equal`. model-free 60분 run의 단계별 peak working set과 audio_quality 타이머를 A/B한다.
- **선행 기록**: 없음 (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 가능 · 판정 가드 조건부 유지. x_lvl의 마지막 사용은 179행이고 x는 218행까지 쓰인다: 확인했다. hum의 임시 약 460 MB도 맞다(256 x 64000 x 8 = 131 MB짜리 fr, fr*window, spec과 65 MB짜리 제곱 배열들). 빠진 점: 현재 단계 peak는 rms 구간의 24 byte/표본(x, x_lvl, np.pad 사본)과 hum 구간의 16 byte/표본 + 460 MB 중 큰 쪽이고 60분에서 둘이 같다. 그래서 (a)만으로는 60분보다 긴 파일의 단계 peak가 줄지 않고 DSP-02/LME-01의 pad 제거가 함께 있어야 한다. (a) `del x_lvl`은 E0이고 손실이 없으며 LME-01의 'x_lvl 조기 해제'와 겹치므로 합친다. (b)는 값이 같다(평균은 같은 연속 float64 배열의 같은 reduce, 나머지는 원소별 변환 뒤 같은 연산). 그러나 평균을 위한 전체 길이 float64 임시가 여전히 한 번 필요하고 변환 pass가 1회에서 4회로 늘어 '어느 항목도 느려지지 않음' 규칙에 걸릴 수 있다(추정 +0.1-0.3 s/오디오 시간). guard: `levels is None` fallback의 measure_levels(x)는 dtype 없이 np.asarray만 하므로 float64 입력을 유지하고, `np.empty_like(x)`가 float32 배열을 만들지 않게 하며, frame_signal의 앞뒤 zero pad를 chunk 변환에서 그대로 재현한다. test는 float32 입력에서 dc_block, rms_db_track, hum_frequency_hz의 array_equal이고, model-free 60분의 단계 peak와 타이머를 DSP-01/02와 묶어 A/B한다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 가능. 독립 추정: 현재 단계 peak = max(rms 시점 4n + 8n + 8n + 8n = 28n, hum 시점 20n + 393 MB)이고 교차점은 8n = 393 MB, 즉 약 51분이다. 60분(n = 57.6M)은 28n = 1613 MB다. (a)만: 51분 미만 파일은 hum 시점 -8n, 그보다 긴 파일은 0이다. DSP-02 + (a): max(20n, 12n + 393 MB) = 1152 MB(60분). (b)까지: 12n = 691 MB(평균용 8n 임시 또는 x_lvl이 바닥이다), 100분은 2.69 GB -> 1.15 GB다. 시간: (b)는 122행의 전체 변환 1회(461 MB 새 page)를 chunk 변환 3회로 바꿔 제안대로면 +0.1-0.2 s/오디오 시간이고, 아래 수정안이면 0에 가깝다(측정 필요). quick suite는 wall 0 s, peak RAM 0 MB다. (a)는 E0이고 반론이 없다: x_lvl은 179행 뒤로 쓰이지 않으며 del은 `if n_speech:` 블록 밖에 둔다. 다만 (a)만으로는 약 51분보다 긴 파일의 단계 peak가 줄지 않아 DSP-02와 함께여야 한다. (b)의 반론: 평균을 위한 8n 임시가 남고, 제안대로면 변환 pass가 늘어 model-free / CPU 모드에서 '어느 항목도 느려지지 않음'에 걸린다. 수정안: float32 입력이면 dc_block이 출력 buffer에 직접 변환해 그 buffer에서 평균을 구하고(같은 연속 float64 배열의 같은 reduce) 블록별로 읽은 뒤 덮어쓰면 추가 pass도 추가 임시도 없다. rms와 hum의 chunk 변환은 호출 지역 scratch를 재사용한다. float64 입력(prosody, 손으로 만든 Context)은 호출자의 배열을 덮어쓰지 않도록 지금 경로를 그대로 타고, np.empty_like(x)가 float32 출력을 만들지 않게 한다. levels is None fallback의 measure_levels는 push가 블록마다 float64로 바꾸므로 float32를 줘도 값이 같다. (b)는 DSP-02의 helper에 의존하고 이 단계가 process peak인 경우(model-free, 매우 긴 파일)에만 지표에 보이므로, 60분과 100분 model-free에서 단계 peak와 타이머를 A/B한 뒤에만 넣는다.

#### LME-01 · frame_signal의 전체 길이 np.pad 제거와 x, x_lvl 조기 해제로 prosody/audio_quality의 float64 피크를 배열 2개로 낮춘다
- **등급**: 영향 A · 정확성 E1 · 공수 M · 우선순위 P0 · 분류 memory-ram · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/dsp.py:134-143; src/audioanalizer/dsp.py:146-177; src/audioanalizer/dsp.py:312-333; src/audioanalizer/pipeline/stages/prosody.py:147,185-218; src/audioanalizer/pipeline/stages/audio_quality.py:122-218`
- **현재 동작**: `frame_signal`은 `xp = np.pad(x, (pad, pad + frame_len))`로 전체 길이 float64 사본을 만든다. prosody에서 5회(rms 2, f0_track 1, ac_level 2), audio_quality에서 2회 호출된다. prosody는 `x`(147), `x_lvl`(189), hum이 있으면 `x_f0`(196)를 `__call__`이 끝날 때까지 쥐고 있어 전체 길이 float64가 동시에 3-4개 산다. audio_quality는 x, x_lvl, pad로 3개다. 배열 하나는 분당 7.68 MB이므로 5분에 38 MB, 100분에 768 MB이다.
- **제안**: (1) 프레임 행 [a,b)를 `x[a*hop-pad : (b-1)*hop-pad+frame_len]`의 `sliding_window_view(...)[::hop]` 뷰로 직접 주는 블록 함수를 dsp에 둔다. 양 끝 블록만 작은 0 패딩 사본을 쓴다. `rms_db_track`(8192행 단위)과 `f0_track.block`(_F0_BLOCK_FRAMES 단위)이 이 함수를 쓴다. (2) `_whole_file_tracks`가 x를 직접 만들고 순서를 x_lvl -> raw -> intensity -> (x 해제) -> notch로 x_f0 -> (background, x_lvl 해제) -> filtered -> f0로 바꾼다. (3) audio_quality는 hum 값을 먼저 계산하되 경고는 지금 자리에서 내고, rms 뒤에 x를 놓는다.
- **기대 효과**: 이득의 대부분인 pad 사본 제거 (1)은 DSP-02와 같은 변경이다. 고유분인 (2)는 hum이 검출된 파일에서만 child peak를 배열 3개에서 2개로 낮춘다(-8n byte, 100분 -768 MB): hum이 없으면 raw/intensity 시점에 x와 x_lvl이 둘 다 필요해 peak는 2개 그대로다. (3)은 audio_quality에서 hum 임시와 x_lvl의 겹침만 없애므로 DSP-01을 적용한 뒤에는 약 50 MB이고 DSP-04가 더 완전하다. quick meeting에서는 -38 MB 안팎이다. (분석가 원추정: 자식 프로세스의 전체 길이 float64가 3-4개에서 2개로 준다. 5분에 -38~-77 MB(자식 피크 375 MB 기준), 100분에 -0.77~-1.54 GB이다. 주 프로세스의 audio_quality 구간은 100분에 -768 MB이다. 전체 길이 사본 7회(분당 54 MB의 memcpy와 페이지 폴트)도 사라진다. 시간 이득은 측정 필요.; 근거 유형: 정적 추정)
- **무손실 근거**: 각 프레임 행의 float64 값, 모양, stride가 같고 base 포인터의 정렬만 다르다. `einsum('ij,ij->i')`와 `mean(axis=1)`의 누산 순서가 정렬에 좌우되지 않음을 MSI의 numpy에서 array_equal 테스트로 증명해야 한다. 계산 순서 변경은 서로 독립인 값이라 E0이다.
- **잃을 수 있는 것**: numpy 버전에 따라 einsum의 SIMD 경로가 정렬에 의존하면 마지막 비트가 달라질 수 있다. 그 경우 noise floor나 voicing 판정이 뒤집힐 수 있으므로 테스트가 실패하면 그 호출만 기존 경로를 유지한다. `_whole_file_tracks`의 시그니처가 바뀌어 테스트 수정이 필요하다.
- **검증 방법**: tests/test_speed_equivalence.py 방식으로 `rms_db_track`, `ac_level_db_track`, `f0_track`의 구/신 결과를 무작위 신호와 실제 오디오에서 `np.array_equal`로 비교한다. hop 배수가 아닌 길이와 frame_len보다 짧은 입력을 포함한다. prosody 자식의 peak working set을 5분과 60분에서 전후 비교한다.
- **선행 기록**: R34(prosody 자식 프로세스, 채택), R137(prosody 장시간 미프로파일). 메모리 각도는 기록에 없다. (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 틀린 부분: x_lvl과 x_f0는 `_whole_file_tracks`의 지역 변수라 그 함수가 끝날 때(218행) 풀리고 `__call__` 끝까지 남는 것은 x뿐이다. track 계산 동안 3-4개가 겹친다는 것은 맞다. (1)은 DSP-02로 합치고 이 항목에는 순서 변경만 남긴다: 서로 독립인 값이라 E0이고, x를 임시 인자로 넘기고 함수 안에서 del하면 시그니처를 바꿀 필요가 없으며 tests에 `_whole_file_tracks`를 직접 부르는 곳도 없다. (3)의 손실 시나리오: hum 계산이 앞에서 실패하면(131 MB 할당의 MemoryError) 지금은 먼저 나가던 CLIPPING/NOISE_GATED/DROPOUT 경고가 실패 전에 기록되지 않아 STAGE_FAILED 때의 경고 목록이 달라진다. 그래서 (3)은 넣지 않고 DSP-01과 DSP-04로 대신하는 쪽이 안전하다. 먼저 60분 파일에서 hum이 있는 경우와 없는 경우의 child peak working set을 잰다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 가능. 독립 추정: (1)은 DSP-02와 같은 8n byte다. 고유분 (2): hum이 없으면 child의 peak는 raw / intensity 시점의 4n + 8n + 8n = 20n으로 그대로이고(DSP-02 적용 뒤 기준), NCCF 구간(60분 profile에서 tracks 5.6 s 중 4.4 s)과 그 뒤의 voice-quality 대기 동안만 8n 준다. hum이 있으면 peak 28n -> 20n, 즉 -8n이다(5분 38 MB, 100분 768 MB). (3)은 DSP-04(a)와 같은 효과다(hum 시점 -8n). 제안의 '100분 -0.77~-1.54 GB' 가운데 DSP-02와 겹치지 않는 것은 hum 파일의 0.77 GB뿐이고, 시간 이득은 0이다. (1)은 DSP-02와 같은 변경이므로 합치고 고유분은 (2)뿐이다: 영향 등급 S는 과대다. (2)는 값이 서로 독립이고 ctx에 쓰기 전에 모두 끝나므로 E0이며 실패 경로도 같다. 구현 함정: 첫 verifier의 '함수 안에서 del'은 __call__의 지역 변수 x가 참조를 쥐고 있어 아무것도 풀지 못한다. _whole_file_tracks가 ctx.audio에서 직접 변환하거나 호출자가 참조를 넘기고 버려야 하고, hum fallback(prosody.py:153)이 x를 쓰는 경로에서 변환이 두 번 일어나지 않게 한다. tracks가 끝난 뒤 __call__에서 x를 버리는 것만으로도 voice-quality 대기 동안 8n이 준다(E0). loss를 possible로 둔 이유는 (3)이다: hum 계산이 MemoryError 등으로 앞에서 실패하면 CLIPPING / NOISE_GATED / DROPOUT 경고가 기록되기 전에 단계가 끝나 STAGE_FAILED 때의 경고 목록이 달라지므로 (3)은 빼고 DSP-04(a)의 del x_lvl로 대신한다. child의 peak working set을 hum 유무로 5분과 60분에서 재야 한다.

#### DSP-05 · f0_track이 에너지 gate 아래라 유성이 될 수 없는 프레임에도 NCCF를 계산한다
- **등급**: 영향 B · 정확성 E1 · 공수 S · 우선순위 P1 · 분류 redundant-work · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/dsp.py:329-369; src/audioanalizer/pipeline/stages/prosody.py:207-218`
- **현재 동작**: `voiced = np.isfinite(f0) & (clarity >= clarity_threshold) & (rms >= energy_gate)`에서 `rms`와 gate(`noise_floor_db + voicing_margin_db` 또는 `max(min_db, rms.max() - rel_db)`)는 NCCF 전에 이미 정해진다. 그런데 모든 프레임에 rfft/irfft를 돌린 뒤 gate 아래 프레임의 f0를 NaN으로 버린다. prosody는 `f0.f0_hz`와 `f0.voiced`만 쓰고(218행), src 안에 `F0Result.clarity`를 읽는 곳은 없다(Grep 확인).
- **제안**: 키워드 `gate_first: bool = False`를 더한다. True면 361-364행의 gate 계산을 `run_blocks` 앞으로 옮기고 `need = rms >= energy_gate`를 만든다. `block`은 `sel = np.flatnonzero(need[a:a+B])`가 비면 바로 끝내고, 아니면 `frames[a:a+B][sel]` 행만 계산해 `f0[a + sel]`, `clarity[a + sel]`에 쓴다. prosody 호출만 `gate_first=True`를 넘긴다. 기본값 False에서는 지금의 F0Result(clarity 포함)가 그대로다.
- **기대 효과**: f0_track 4.4 s/60분(laptop, 1 thread, profiler)에 gate 아래 비율 g(회의 0.2-0.4 추정, 미측정)를 곱해 0.9-1.8 s/오디오 시간의 CPU다. 4 thread에서는 wall 0.3-0.6 s이고, GPU 경로에서는 child 안이라 wall 이득이 0이며 model-free / CPU-only의 긴 파일에서만 wall로 보인다. (분석가 원추정: gate 아래 프레임 비율 g만큼 NCCF가 준다. profile의 4.4 s/60분에 g = 0.3을 넣으면 약 1.3 s/오디오 시간(단일 thread)이다. g는 측정 필요. quick meeting에서는 child 안이라 wall 변화가 거의 없다.; 근거 유형: 측정 필요)
- **무손실 근거**: numpy.fft는 행마다 독립이라(R134: 블록 크기와 무관하게 같은 값) 계산되는 프레임의 f0, clarity는 같은 연산이고, 건너뛴 프레임은 어차피 voiced False, f0 NaN이다. median 필터 입력도 같다. 건너뛴 프레임의 clarity만 0으로 달라지며 이는 flag 뒤에 둔다.
- **잃을 수 있는 것**: `gate_first=True`에서 F0Result.clarity의 의미가 바뀌므로 문서화가 필요하다(현재 소비자 없음). 완전 유성 신호에서는 `need` 계산과 fancy index 사본만큼 미세하게 느려질 수 있어 `sel`이 블록 전체면 view 경로를 쓴다.
- **검증 방법**: 기존 test_f0_track_on_the_searched_lags_equals_every_lag의 4개 신호 × 3개 인자에서 `gate_first=True`의 f0_hz(equal_nan), voiced가 기본 경로와 `array_equal`임을 확인한다. EN2002b-5m에서 g와 prosody 타이머를 잰다.
- **선행 기록**: R134 (탐색 lag만 정규화, 블록 thread 채택) (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. src에서 f0_track 호출은 prosody.py:207 하나뿐이고 F0Result.clarity를 읽는 곳은 없음을 Grep으로 확인했다(text_metrics의 _CLARITY는 다른 것). rms와 gate는 NCCF 전에 정해지고, 건너뛴 프레임은 366행에서 어차피 NaN이 되므로 median 필터 입력과 f0_hz, voiced가 같다. 행 선택은 블록 구성이 달라지는 것과 같아 R134의 '어떤 블록 크기든 같은 값'에 기대지만, 1행짜리 블록과 gather 사본(연속 배열)에서의 mean / cumsum / numpy.fft 동일성은 test로 고정해야 한다. 속도 guard: gather 사본에는 `fr -= mean`을 in-place로 써서 할당 수를 지금과 같게 하고, sel이 블록 전체면 view 경로를 쓴다(그렇지 않으면 거의 전부 유성인 블록에서 2.7 MB 사본만큼 느려진다). profile의 기준값 자체가 불확실하다(block cum 7.377 s가 f0_track cum 4.417 s보다 크다): MSI에서 g와 f0_track 시간을 먼저 잰다.

#### DSP-07 · _nan_median_filter가 np.nanmedian(axis=1)의 masked-array 경로를 타고, 전부 NaN인 창마다 warning 호출이 일어난다 (결과는 유성 프레임에서만 쓰인다)
- **등급**: 영향 B · 정확성 E1 · 공수 S · 우선순위 P1 · 분류 vectorization · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/dsp.py:256-267; src/audioanalizer/dsp.py:365-369`
- **현재 동작**: `np.nanmedian(win[a : a + _MEDIAN_CHUNK], axis=1)`은 창 길이 5(< 600)라서 numpy의 `_nanmedian_small` 경로(masked array 정렬 median, 그리고 all-NaN slice마다 `warnings.warn` 한 번)를 탄다. f0는 무성 프레임에서 NaN이므로 휴지와 무성 구간의 거의 모든 창이 all-NaN이고, `simplefilter('ignore')`는 호출 자체를 없애지 못한다. 369행은 그 결과를 `np.where(voiced, ..., np.nan)`으로 유성 프레임에서만 쓴다. 합성음 profile은 전부 유성이라 이 비용이 보이지 않는다.
- **제안**: `f0_track` 안에서 `idx = np.flatnonzero(voiced)`의 창만 계산한다: `s = np.sort(win[idx_chunk], axis=1)`(NaN은 끝으로), `cnt = k - np.isnan(s).sum(axis=1)`(유성 프레임은 자기 자신이 유한하므로 >= 1), `med = (s[r, (cnt - 1) // 2] + s[r, cnt // 2]) / 2.0`, `f0_out = full(nan); f0_out[idx] = med`. `_nan_median_filter` 자체는 다른 호출자를 위해 둔다.
- **기대 효과**: 60분은 36만 프레임이고 all-NaN 창이 40-60 %면 warn 호출 15만-20만 회 × 1-2 µs = 0.2-0.4 s에 masked median 약 0.1 s가 더해져 CPU 0.2-0.5 s/오디오 시간이다. quick meeting에서는 child 안의 25-40 ms라 wall은 0이다. inline 실행에서는 이 루프가 GIL을 쥔 채 voice-quality thread와 다투므로 그만큼 실제 wall이 준다. (분석가 원추정: 측정 필요: 실제 음성에서 all-NaN 창 수(프레임의 30-60 % 추정, 60분에 10만-20만 회) × warn 호출 비용과 masked median 비용. 0.1-0.5 s/오디오 시간으로 추정한다.; 근거 유형: 측정 필요)
- **무손실 근거**: numpy의 masked median은 유한값 개수 n에 대해 정렬된 값의 (low + high) / 2(홀수면 같은 원소 두 번)를 내며 제안식과 같은 두 원소의 같은 연산이다. 유성 프레임 밖의 값은 369행에서 버려진다. test로 bit 동일을 증명한다.
- **잃을 수 있는 것**: numpy 내부 구현에 대한 추정(`_nanmedian_small`과 warn 루프)이 MSI의 numpy 버전에서 다르면 이득이 작다. 출력 손실은 없다.
- **검증 방법**: 실제 f0 track과 무작위 NaN 패턴에서 현재 369행 결과와 `array_equal(equal_nan=True)`. EN2002b-5m에서 `_nan_median_filter` 타이머와 all-NaN 창 수를 잰다.
- **선행 기록**: 없음 (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. numpy의 nanmedian은 축 길이 600 미만에서 `_nanmedian_small`(masked array median 뒤 all-NaN slice마다 warnings.warn)을 타고, `simplefilter('ignore')`는 호출을 없애지 못한다는 설명이 맞다. masked median은 유한값 수 cnt에서 정렬값 s[h-1]과 s[h]의 합을 2로 나누고 홀수면 s[h]를 두 번 쓰므로 제안식 (s[(cnt-1)//2] + s[cnt//2]) / 2.0과 같은 두 원소의 같은 연산이다(cnt 1-5를 손으로 확인했다). f0는 유한 양수라 inf 정렬 문제도 없고, 유성 프레임은 자기 값이 유한해 cnt >= 1이다. guard: 유성 프레임이 0개인 경우, n_frames < median_frames, 짝수 median_frames, cnt가 짝수인 창을 포함한 무작위 NaN 패턴에서 array_equal(equal_nan=True)을 본다. `_nan_median_filter`는 test_speed_equivalence.py:273의 옛 f0_track reference가 쓰므로 그대로 둔다. 실제 음성의 all-NaN 창 수와 타이머를 먼저 잰다.

#### DSP-08 · audio_quality의 hum 검출은 x만 필요하다: dc_block / level track / Welch 옆 thread로 옮긴다
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 concurrency · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/audio_quality.py:122,134,149-183,218-221; src/audioanalizer/dsp.py:1141-1157 (hum_frequency_hz), 977-1009 (_welch_block_mean, _welch_sum)`
- **현재 동작**: `hum = dsp.hum_frequency_hz(x, sr)`는 raw x와 sr에만 의존하는데 단계의 맨 끝에서 순차로 돈다. ingest가 levels를 넘기는 실제 run에서 hum은 단계 자체 작업의 가장 큰 항이다(profile 60분: 단계 7.45 s 중 levels 3.78 s를 빼면 약 3.7 s, 그중 hum 1.66 s).
- **제안**: 길이 검사(134행) 뒤에 단일 worker thread로 `hum_frequency_hz(x, sr)`를 제출하고 218행 자리에서 `result()`를 받는다. `ctx.warn('HUM_DETECTED', ...)` 호출 위치와 순서는 그대로 둔다. 짧은 파일(예: 4 s 미만)은 지금처럼 inline으로 둔다. DSP-01을 먼저 적용해 임시 메모리가 겹치지 않게 한다.
- **기대 효과**: quick meeting의 0.1 s는 wall로는 0이다: front가 pyannote 대기(약 3.8 s)에 묶여 있어 main 시간을 줄여도 대기가 늘 뿐이다. 긴 파일에서는 hum 1.66 s/60분(laptop profile, 1799 segment x 약 0.9 ms)이 상한이고 메모리 대역폭을 나눠 쓰므로 1.0-1.5 s/60분 정도로 본다. LCP-06이 채택되면 단계 전체가 main 경로 밖이라 추가 이득은 0이다. (분석가 원추정: 단계 wall에서 hum 시간만큼(profile 1.66 s/60분의 대부분, quick meeting 약 0.1 s) 줄 수 있다. front에서 GIL을 쥔 import thread와 겹칠 때의 실제 이득은 측정 필요.; 근거 유형: 측정 필요)
- **무손실 근거**: 같은 입력에 같은 함수를 한 번 호출하고 결과를 같은 자리에서 쓴다. 바뀌는 것은 실행 시점뿐이다.
- **잃을 수 있는 것**: DSP-01 없이 적용하면 hum의 임시 460 MB가 x_lvl·pad와 겹쳐 peak RAM이 오른다. thread 안의 예외는 `result()`에서 다시 올라오므로 STAGE_FAILED 동작은 유지된다.
- **검증 방법**: thread 1개/없음에서 AudioQuality 출력과 warning 목록의 완전 동일 test. model-free 20분/60분과 quick meeting에서 audio_quality 타이머와 peak RAM을 A/B한다.
- **선행 기록**: R36 (CPU 단계를 GPU 단계 옆으로: 보류, 이것은 단계 내부 thread라 다르다), R37 (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 과대 · 손실 가능 · 판정 가드 조건부 유지. hum이 x와 sr에만 의존하고 단계 끝에서 순차로 도는 것, profile의 7.45 / 3.78 / 1.66 s는 모두 확인했다. 출력은 E0이다: 같은 함수와 입력이고, result()를 218행 자리에서 받으면 warning 순서와 STAGE_FAILED 동작(먼저 난 예외가 먼저 올라오고 ctx.audio_quality는 None으로 남음)이 같다. 손실은 메모리다: hum의 임시가 rms 구간(24 byte/표본)과 겹쳐 단계 peak가 60분 이상에서 +460 MB(60분 1382 -> 1842 MB, +33 %), 8.5분 이하에서 +8 byte/표본 오른다. 이 단계가 process peak인 model-free/CPU-only 긴 파일에서는 +10 % 규칙을 넘는다. 그래서 DSP-01(hum 임시 축소)이 선행 조건이고 그 뒤에는 hum 시간 자체가 줄어 이득도 작아진다. guard: 길이 gate는 4 s가 아니라 분 단위로 두고, 앞 구간에서 예외가 나도 worker를 반드시 회수하며, LCP-06이 채택되는 모드에서는 넣지 않는다(그때는 drop). 먼저 잴 것은 DSP-01 적용 뒤 model-free 20분/60분의 audio_quality 타이머와 peak RAM이다.

#### DSP-09 · _welch_sum의 블록은 서로 독립이다: run_blocks로 계산하고 블록 순서대로 누적한다
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 concurrency · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/dsp.py:994-1009; src/audioanalizer/dsp.py:1026-1039; src/audioanalizer/dsp.py:79-92`
- **현재 동작**: `for s0 in range(0, n_seg, _WELCH_BLOCK_SEGMENTS): ... total += _welch_block_mean(...) * k`가 블록을 순차로 돈다. 블록 안의 일은 scipy.fft와 numpy 산술이라 GIL을 놓는다. profile 60분에서 `_welch_sum` 누적 5.58 s(1859회 호출, `_welch_block_mean` 2320회)다.
- **제안**: `_welch_sum`에서 블록별 결과를 미리 잡은 list의 자기 자리에 쓰는 함수를 `run_blocks`에 넘기고, 끝난 뒤 블록 순서대로 `total += part[i]`를 한다. 블록이 1개면 inline이다. audio_quality(메인 프로세스)의 호출에만 켜고, 화자 thread 안에서 도는 prosody의 tilt 호출은 `threads=False`로 둔다.
- **기대 효과**: quick suite에서는 0이다: 5분 파일의 hum Welch는 149 segment로 블록 1개이고, audio_quality 조각(nperseg 512)은 4.1 s보다 긴 조각만 블록이 2개 이상이다(60분 profile: _welch_sum 1859회에 블록 2320개). model-free 60분에서 hum 8블록 1.66 s가 메모리 대역폭 한계로 많아야 0.6-0.8 s 줄고, DSP-01을 먼저 적용하면 남는 이득은 0.4-0.5 s/오디오 시간 수준이다. (분석가 원추정: 측정 필요. audio_quality의 Welch 부분(60분 profile에서 hum 1.66 s + 조각 약 1 s)이 thread 수에 따라 줄 수 있으나 메모리 대역폭 한계(R136)로 2배 안팎을 넘기 어렵다고 본다.; 근거 유형: 측정 필요)
- **무손실 근거**: 블록 구성과 블록 내부 연산이 그대로이고 누적 순서도 블록 순서로 고정하므로 합산 순서가 같다. f0_track의 블록 thread와 같은 논리이며 test로 증명한다.
- **잃을 수 있는 것**: hum(nperseg 64000)에서 thread 수만큼 블록 임시 메모리가 겹치므로 DSP-01의 행 분할이 선행되어야 한다. 조각이 짧고 많은 경우 thread 시작 비용이 이득을 넘지 않게 블록 2개 이상일 때만 켠다.
- **검증 방법**: AUDIOANALIZER_CPU_THREADS 1과 4에서 `_welch_sum`의 `array_equal`(test_f0_track_threads_change_no_bit 방식). audio_quality 타이머를 model-free 60분과 quick meeting에서 A/B한다.
- **선행 기록**: R55, R134 (run_blocks), R135, R136 (4 thread 초과 기각) (검증: 일부 선행)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 코드 사실은 맞다: 블록은 서로 독립이고 블록 순서로 누적하면 연산과 순서가 그대로라 scheduling만 바뀐다(E0, 그래도 thread 1/4 array_equal test를 둔다). 손실 시나리오는 메모리다: nperseg 64000에서는 블록 하나가 임시 393-458 MB라 4 thread면 1.6-1.8 GB가 겹쳐 peak RAM 규칙을 깬다. 따라서 DSP-01의 행 분할이 선행되거나 블록 임시 크기(k·nperseg)에 상한을 둔 경우에만 thread를 켜야 한다. GPU 실행의 front에서는 pyannote import가 GIL을 쥐고 있어 worker 시작과 종료마다 GIL 대기가 늘 수 있고 그 구간은 어차피 대기 뒤에 숨어 있으므로, 이득은 model-free 장시간 파일에서만 재야 한다. R135가 prosody tilt의 Welch를 화자 thread에 이미 올렸으므로 그 호출은 inline으로 두는 제안대로가 맞다.

#### LCP-06 · audio_quality 를 `_Beside` thread 로 돌려 diarization 과 language ID 옆에 둔다 (prosody child 시작 전에 join)
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 concurrency · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/audio_quality.py:115-140; src/audioanalizer/pipeline/runner.py:137,153-200,215-225,267-286 (join과 _start_children 호출은 277-280); src/audioanalizer/pipeline/stages/prosody.py:120,124,150-154; src/audioanalizer/pipeline/stages/assemble.py:51,137`
- **현재 동작**: audio_quality 는 VAD 뒤 main thread 에서 직렬로 돈다(meeting 0.423 s [3.2절 new10]). 그동안 GPU 는 논다. 결과를 읽는 곳은 prosody(`hum_detected_hz`, prosody.py:150-154)와 assemble 뿐이다. prosody 는 `requires` 에 audio_quality 를 적지 않고 None 이면 `dsp.hum_frequency_hz` 를 스스로 계산한다.
- **제안**: audio_quality 를 `_BESIDE` 에 넣는다. join 규칙에 '다음 stage 의 `requires` 또는 `child_reads` 가 이 stage 의 필드를 읽으면 먼저 take_back' 을 더하고, `_start_children` 이 prosody child 를 만들기 전에 적용한다. 그러면 join 은 STT 시작 직전이 된다. `ctx.extras.pop("levels")` 는 shallow copy 가 같은 dict 를 공유하므로 그대로 동작한다.
- **기대 효과**: quick suite는 0 s로 본다: meeting의 Diarization 7.59 s 중 pyannote 실행은 3.76-3.81 s이고 나머지 약 3.8 s가 import/load 대기라, main에서 0.42 s를 빼도 그 대기가 그만큼 늘 뿐이다. import가 VAD 중에 끝나는 긴 GPU 파일에서는 0.085 s/분(100분 약 8.5 s, 전체 약 1500 s의 0.6 %)이 상한이고, model-free는 MSI EN2002a 35.7분의 3.5 s(R56)가 상한이나 GIL 경합 때문에 측정 전에는 알 수 없다. (분석가 원추정: meeting 은 상한 0.42 s 다. front 가 GIL 포화라 실제는 0-0.2 s 로 본다. 긴 파일은 main 경로에서 0.085 s/오디오 분 (0.423 s / 5분)이 빠져 100분에 약 8.5 s 다. model-free 60분은 simple diarization 10.97 s 옆에서 최대 약 3.7 s 다(laptop profile, measure_levels 제외).; 근거 유형: 로그에서 유도)
- **무손실 근거**: 같은 함수가 같은 입력(audio, speech_regions, extras)으로 돈다. 그 사이의 diarization 과 language_id 는 이 필드를 읽지도 쓰지도 않는다. warning 순서는 `said` 가 원래 순서로 되돌린다.
- **잃을 수 있는 것**: join 규칙이 빠지면 child 가 `audio_quality=None` 을 받아 hum 을 다른 경로로 계산한다(값이 같은지 미확인, 시간은 늘어난다). audio_quality 의 float64 사본(100분에 768 MB의 여러 배)이 diarization 과 겹쳐 긴 파일의 peak RAM 이 오를 수 있다(측정 필요). 짧은 파일에서는 GIL 경합으로 language ID 가 조금 느려질 수 있다.
- **검증 방법**: test_e2e_model_free 에 beside on/off 출력 동일을 넣는다. MSI 에서 meeting 과 30분 이상 파일의 driver wall, front 시간, peak RAM 을 A/B 한다.
- **선행 기록**: R36, 6절 23번 (보류된 lead 다. 여기서는 정확한 join 조건과 prosody 의 선언되지 않은 읽기를 특정했다) (검증: 일부 선행)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 가능 · 판정 가드 조건부 유지. 코드 사실은 모두 맞다: audio_quality와 loudness_short_term을 읽는 곳은 prosody.py:150-154와 assemble.py:51,137뿐이고, extras["levels"]는 audio_quality만 읽으며, speech_regions는 vad.py:91에서만 대입된다. finding이 '미확인'이라 한 fallback도 값은 같다: prosody가 None을 받으면 같은 float64 입력에 같은 hum_frequency_hz를 부르므로 join 규칙이 빠져도 출력은 같고 시간만 는다. 손실 시나리오는 둘이다. (1) 긴 파일의 peak RAM: 지금 혼자 도는 약 24 byte/표본의 float64 임시(x, x_lvl, np.pad 사본; 100분 약 2.3 GB)가 diarization과 language ID의 작업 메모리와 겹친다. (2) model-free/CPU-only: simple diarization은 Python loop라 GIL을 쥐고, audio_quality의 조각별 Welch loop는 numpy 호출마다 GIL을 다시 얻어야 해서 thread가 크게 늘어질 수 있고(R30, R34와 같은 현상) STT 직전 join이 직렬보다 늦어질 수 있다. guard: 길이 gate(짧은 파일은 이득이 0이므로 inline), child_reads 기반 join을 _start_children 앞과 prosody 자신의 자리 양쪽에 적용, DSP-04/LME-01로 float64 사본을 먼저 줄인다. 먼저 잴 것은 30분 이상 GPU 파일과 model-free 60분의 wall과 peak RAM A/B이고, 동등성 test는 test_e2e_model_free.py:268의 fake_beside 방식으로 beside on/off 출력과 warning 순서의 완전 동일이다.

### 6.4.4 채택 후보 (영향 C: 미세 최적화 · 코드 건강)

#### DSP-10 · _F0_BLOCK_FRAMES = 512는 nfft 2048에서 cache 크기가 아니다 (블록당 약 40 MB): 블록 크기 재측정
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 config-ops · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/dsp.py:65; src/audioanalizer/dsp.py:332-342`
- **내용**: 주석은 'this one is cache-sized'라고 하지만 파이프라인 프레임 667 / nfft 2048에서 한 블록은 `fr` 2.7 MB × 2, `spec` 8.4 MB, `np.conj(spec)` 8.4 MB, 곱 8.4 MB, irfft 출력 8.4 MB, `sq` 2.7 MB 등 약 40 MB를 thread마다 만진다. 4 thread면 L3도 넘는다. `cpu_threads()`의 '블록이 메모리 대역폭을 나눠 쓴다'는 관찰과 맞는다. → 64, 128, 256 프레임 블록을 1 thread와 4 thread에서 측정해 가장 빠른 값을 고른다(블록당 numpy 호출 약 25회의 고정 비용과의 균형). 값은 블록 크기와 무관하게 같다(R134에서 확인). 함께 `np.multiply(spec, np.conj(spec), out=spec)`로 곱 임시를 없앤다.
- **효과와 무손실 근거**: 확인 불가(측정 없음): 블록당 약 40-45 MB 임시 배열(spec, conj, 곱, irfft 각 8.4 MB)의 할당과 page fault가 블록 6.3 ms 중 1-2 ms라고 보면 f0_track의 10-25 %(60분에 0.4-1.1 s CPU)가 상한이다. GPU 경로에서는 child 안이라 wall 이득이 0이다. (측정 필요) / 프레임마다 NCCF가 독립이라 블록 크기가 값을 바꾸지 않는다(R134의 f0_chk.py와 주석). in-place 곱은 같은 원소 연산이다.
- **검증 판정**: 사실 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 산술은 맞다: 512x1025 complex128 = 8.4 MB, 512x2048 float64 = 8.4 MB, fr 2.7 MB이고 4 thread면 약 170 MB를 만진다. R134는 블록 크기별 값의 동일(f0_chk.py)만 기록했고 크기별 시간 표는 registry에 없다. 값은 프레임별 독립이라 같고 `np.multiply(spec, np.conj(spec), out=spec)`도 같은 원소 연산이다. 채택 조건은 측정뿐이다: 64 / 128 / 256 / 512를 1 thread와 4 thread, 짧은 clip과 긴 파일에서 MSI로 재고, 모든 조합에서 512보다 느리지 않은 값만 고른다(작은 블록은 Python 고정 비용이 는다). in-repo test에는 블록 크기 monkeypatch가 아직 없으므로 더한다.

#### DSP-11 · LevelMeter의 push당 고정 일: clipping이 없는 블록의 bool_runs, 2 s 블록 전체를 복사하는 _tp_left, mono의 sum(axis=1)
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/dsp.py:741-757; src/audioanalizer/dsp.py:1163-1171; src/audioanalizer/dsp.py:736; src/audioanalizer/dsp.py:712; src/audioanalizer/dsp.py:732-735`
- **내용**: `_clipping`은 `hot`에 True가 하나도 없어도 채널마다 `bool_runs`(int8 변환, concatenate, diff, 비교 2회, flatnonzero 2회)를 돈다(profile 60분 0.41 s). `self._tp_left = np.concatenate([self._tp_left, pending[:n_own]])[-_TRUE_PEAK_PAD:]`는 마지막 64 프레임을 얻으려고 2 s 블록을 복사하고 그 사본을 view로 붙잡는다. `np.square(xk).sum(axis=1)`은 mono에서 길이 1인 행의 reduce를 표본 수만큼 돈다. `np.abs`는 `_clipping`과 `_true_peak`에서 따로 계산된다. → `_clipping`: `if not hot.any():`이면 열린 run만 `self._add_run(start, base)`로 닫고 끝낸다(채널별로는 `hot[:, c].any()`). `_tp_left`: `n_own >= _TRUE_PEAK_PAD`이면 `pending[n_own - _TRUE_PEAK_PAD : n_own].copy()`, 아니면 지금 식을 쓴다. `_loudness`: `self.channels == 1`이면 `e = np.square(xk[:, 0])`. true peak의 블록 max는 `max(up.max(), -up.min())` 형태로 임시 없이 구한다.
- **효과와 무손실 근거**: profile 60분에서 _clipping 0.411 s 중 bool_runs 몫 약 0.28 s가 clipping 없는 블록에서 사라지고(hot.any() 55회는 2 ms), 나머지 세 항목은 합쳐 0.05-0.15 s다: 약 0.3-0.4 s/오디오 시간(16 kHz mono). quick meeting은 0.03 s 미만이고 front 대기 안이라 wall 0이다. (정적 추정) / True가 없는 mask의 `bool_runs`는 빈 list라 분기 결과가 같다. `_tp_left`는 같은 64 프레임이다. 원소 하나의 합은 그 원소 자체이고, |max|와 |min|의 큰 쪽은 `abs().max()`와 같은 값이다.
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 유지. bool_runs(1163-1171행)는 True가 없으면 빈 list를 돌려주므로 분기 결과가 같다; `[[0], int8, [0]]`의 concatenate는 int64로 승격되어 100만 표본마다 8 MB 임시 2개를 만든다(주장보다 무겁다). 빠른 경로는 채널 순서대로 `self._open[c] = None`과 `_add_run(start, base)`를 그대로 해야 span 병합 순서가 같다. `np.square(xk[:, 0])`은 길이 1 축의 합을 없애는 것이라 연산이 달라지므로 E0이 아니라 E1로 본다(값은 같다: 제곱은 -0.0을 내지 않는다). `max(up.max(), -up.min())`은 NaN에서도 `max(self._peak, nan)`이 peak를 유지해 지금과 같고 DSP-03이 들어가면 이 항목의 몫은 거의 없다. 실제 run에서는 ingest가 decoder 블록 크기로 push하므로 그 크기에서 다시 재고, test_audio_quality.py:422는 approx 비교라 구/신 `Levels` 완전 동일 test를 새로 둔다. LME-15를 포함한다.
- **동일 제안(병합됨)**: LME-15

#### DSP-12 · Welch의 조각당·블록당 군더더기: 조각마다 rfftfreq와 float64 변환, window 곱의 새 배열, 블록마다의 2배 pass
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/dsp.py:983-991; src/audioanalizer/dsp.py:999-1008; src/audioanalizer/dsp.py:1032-1038`
- **내용**: `welch_psd_pieces`는 조각마다 `np.asarray(piece, float64).ravel()`로 변환한 뒤 `_welch_sum`을 부르고, `_welch_sum`은 조각마다 `np.fft.rfftfreq`와 `np.zeros`를 다시 만들며 nperseg보다 짧은 조각도 변환 뒤에야 버린다(profile 60분: `_welch_sum` 1859회, self 0.32 s). `_welch_block_mean`은 `fr * window`를 새 배열로 만들고, `p[:, 1:-1] *= 2`를 블록마다 돌며, 호출마다 `from scipy import fft`를 실행한다. → `welch_psd_pieces`에서 `len(piece) < nperseg`인 조각은 변환 전에 건너뛰고 `freqs`를 `_welch_sum`에 넘겨 재계산을 없앤다. `_welch_block_mean`에서 `fr *= window`(새로 만든 `fr`에 in-place), `p = np.square(spec.real); p += np.square(spec.imag)`를 쓰고 import를 모듈 수준으로 올린다. 2배는 `_welch_sum`의 `total` 끝에서 한 번 한다.
- **효과와 무손실 근거**: 조각당 rfftfreq / zeros / 변환은 1859회에 약 0.03 s이고, 꽉 찬 블록당 4.2 MB와 2.1 MB 임시 하나씩과 2배 pass가 준다: _welch_block_mean self 1.91 s 중 0.2-0.4 s/오디오 시간으로 본다. 2배 이동을 빼면 0.15-0.3 s이고 quick meeting에서는 0.02 s 미만이다. (정적 추정) / in-place 곱과 제곱 합은 같은 원소 연산이다. 2의 곱은 지수만 바꾸므로 합산 전후 어디에 두어도 overflow와 subnormal 밖에서는 bit가 같다. 건너뛴 조각은 지금도 0 segment다.
- **검증 판정**: 사실 부분 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 코드 사실은 맞다(조각마다 변환 뒤에 길이 검사, 호출마다 rfftfreq와 import, `fr * window` 새 배열). 틀린 점: 'float32 유래 신호에서는 subnormal이 나오지 않는다'는 성립하지 않는다: prosody.py:193-196은 dc_block을 거친 x_lvl 조각을 hum_harmonics_hz(dsp.py:220의 welch_psd_pieces)에 넘기고, IIR 출력은 digital silence가 3 s 넘게 이어지면 1e-150 아래로 감쇠해 periodogram이 subnormal이 된다. 그 범위에서는 fl(2S/k)와 2·fl(S/k)가 달라질 수 있으므로 '2배를 total 끝으로' 항목은 빼고(E0 / E1인 나머지만 채택) _welch_block_mean의 docstring 계약(scipy.signal.welch와 같음)도 지킨다. 짧은 조각 건너뛰기는 2-D 입력에서 len과 ravel 길이가 다르므로 `np.size(piece) < nperseg`로 판정한다. scipy.fft는 scipy.signal이 이미 import하므로 모듈 수준 import에 추가 비용은 없다. test: 150개 경우에서 구 _welch_sum과 array_equal, 짧은 조각과 무음 뒤 감쇠 꼬리가 섞인 welch_psd_pieces의 count와 PSD 동일.

#### DSP-13 · ema_time_aware의 프레임별 Python 루프가 numpy scalar와 np.isfinite를 쓴다
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 vectorization · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/dsp.py:916-930; src/audioanalizer/pipeline/stages/prosody.py:333`
- **내용**: `for i, x in enumerate(v): if np.isfinite(prev): acc += gain[i] * (prev - acc) ...`가 화자별 유성 프레임마다 `np.isfinite` 2회와 numpy scalar 산술 3회를 한다(원소당 1-2 µs 추정). 화자 전체로는 유성 프레임 수(최대 F)만큼 돈다. → `vl = v.tolist(); gl = gain.tolist()`로 Python float list를 만들고 `math.isfinite`로 같은 루프를 돈 뒤 `out = np.array(out_list)`로 돌려준다. 점화식과 순서는 그대로다.
- **효과와 무손실 근거**: profile 60분에서 _affect 전체가 0.421 s(self 0.119)라 ema_time_aware는 0.30 s를 넘을 수 없고 목록(0.082 s까지)에 나오지 않는다: 절감은 0.05-0.2 s/오디오 시간으로 본다. GPU 경로에서는 child 안이라 wall 이득이 0이다. (정적 추정) / numpy float64 scalar와 Python float는 같은 IEEE double 연산이고 연산 순서가 같다. test로 bit 동일을 확인한다.
- **검증 판정**: 사실 확인 · 이득 과대 · 손실 없을 것으로 예상(테스트 필요) · 판정 유지. 루프의 내용은 주장대로다(np.isfinite 2회, numpy scalar 산술). Python float와 np.float64 scalar는 같은 IEEE double이고 두 쪽 모두 곱과 덧셈이 따로 실행되어 FMA 융합이 없으므로 bit가 같다. inf / NaN 입력에서 math.isfinite와 np.isfinite의 판정이 같고, 달라지는 것은 numpy의 RuntimeWarning(invalid / overflow)이 나오지 않는다는 점뿐이며 출력에는 영향이 없다. `np.array(out_list, dtype=np.float64)`로 dtype을 고정하고 빈 입력과 seed 분기는 그대로 둔다. test: NaN, inf, 중복 시각, 역행 시각이 섞인 무작위 입력에서 구 함수와 array_equal(equal_nan=True).

#### DSP-14 · f0_track 블록 안의 fancy index 두 번을 slice로 바꾼다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 data-structure · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/dsp.py:327; src/audioanalizer/dsp.py:340-341`
- **내용**: `e0 = sq[:, frame_len - 1 - lags]`와 `e1 = sq[:, -1:] - sq[:, lags - 1]`은 연속 범위 `lags = arange(lag_lo, lag_hi + 1)`에 대한 fancy index라 블록마다 512×240 gather 사본을 두 번 만든다. → `e0 = sq[:, frame_len - 1 - lag_lo : frame_len - 2 - lag_hi : -1]`(역순 view, lag_hi < frame_len - 1이 보장되어 stop이 음수가 되지 않음)과 `sq[:, lag_lo - 1 : lag_hi]`(view)로 바꾼다. 뒤의 `e0 * e1`은 같은 원소 쌍을 곱한다.
- **효과와 무손실 근거**: 블록당 512x238 gather 2회(약 0.2-0.5 ms)가 사라지나 역순 view 곱은 SIMD 경로를 못 타 일부 상쇄된다: 60분 704 블록에서 0.05-0.3 s(단일 thread)로 본다. quick meeting에서는 prosody가 child 안이라 wall 이득은 0이다. (정적 추정) / 같은 원소를 같은 위치에서 읽는 view다. 이후 연산의 피연산자와 순서가 같다.
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 구성상 없음 · 판정 유지. lags는 arange(lag_lo, lag_hi+1)이고 lag_lo >= 1(lag_min >= 2)이므로 두 slice 모두 같은 원소를 가리킨다. risks의 'lag_hi = frame_len - 2일 때 stop이 -1'은 틀렸다: 그때 stop은 0이고 -1은 320행이 막는 lag_hi = frame_len - 1에서만 나온다. 실제 lag 수는 240이 아니라 238(31..268)이다. 유일한 위험은 속도다: 음수 stride view의 곱이 gather보다 느린 환경이 있으면 e1 쪽 slice만 적용한다. tests/test_speed_equivalence.py:277, 345가 그대로 guard가 되고 frame_len = lag_hi + 2 경계 인자를 하나 더한다.

#### DSP-15 · mask_from_spans의 구간당 scalar searchsorted와 is_digital_silence 중복 계산
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 vectorization · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/dsp.py:1201-1212; src/audioanalizer/pipeline/stages/audio_quality.py:151; src/audioanalizer/pipeline/stages/audio_quality.py:244; src/audioanalizer/dsp.py:813`
- **내용**: `for s, e in spans:` 안에서 `np.searchsorted`를 scalar로 2회씩 부른다(구간당 3-4 µs). 호출은 audio_quality 1회(R 구간)와 prosody 2 + S회(diarization segment 합계 D의 약 2배)다. `is_digital_silence(rms_db)`는 audio_quality 151행, 244행, `noise_floor` 813행에서 같은 track에 세 번 계산된다. → `a = np.searchsorted(times, starts, 'left'); b = np.searchsorted(times, ends, 'right')`를 배열로 한 번씩 부르고 `b > a`인 쌍만 slice 대입 루프(또는 ±1 차분 배열의 cumsum > 0)로 채운다. `_speech_and_noise_floor`에 151행의 `silent`를 인자로 넘긴다.
- **효과와 무손실 근거**: 구간당 scalar searchsorted 2회(약 3 µs씩)가 없어져 D = 2000인 긴 meeting에서 0.01-0.02 s이고, is_digital_silence 재사용은 60분에 36만 원소 비교 한 번(0.2 ms 안팎)이다. quick suite에서는 보이지 않는다. (정적 추정) / 같은 times와 같은 경계값에 대한 같은 searchsorted라 index가 같고 mask는 bool이다. `silent`는 같은 값의 재사용이다.
- **검증 판정**: 사실 확인 · 이득 미미 · 손실 없을 것으로 예상(테스트 필요) · 판정 유지. 호출 수(audio_quality 1회, prosody 2 + S회)와 세 번의 is_digital_silence는 코드와 일치한다. key별 searchsorted는 scalar와 배열 호출이 같은 index를 내고 mask는 bool이라 손실 경로를 찾지 못했다. guard는 빈 spans(reshape(-1, 2)), list가 아닌 iterable, NaN과 역전된 경계, 범위 밖 값의 test 고정이다. 813행의 계산은 noise_floor에 인자를 더하지 않는 한 남는다. 이득이 미세하므로 code health 항목으로만 둔다.

### 6.4.5 조건부 후보 (E3: 출력이 바뀔 수 있어 A/B 규칙으로 동등 이상이 증명될 때만)

#### DSP-06 · f0_track의 nfft가 2·frame_len 기준이라 파이프라인 프레임(667)에서 2048이다: 읽는 lag(<= 268)에는 1024로 충분하다 [E2]
- **등급**: 영향 C · 정확성 E2 · 공수 S · 우선순위 X · 분류 numerics · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/dsp.py:325; src/audioanalizer/dsp.py:337-338; src/audioanalizer/pipeline/stages/prosody.py:198`
- **현재 동작**: `nfft = int(2 ** np.ceil(np.log2(2 * frame_len)))`는 prosody의 `f0_win = max(0.025, 2.5 / cfg.f0_min_hz)`(667 표본)에서 2048이 된다. 자기상관에서 읽는 것은 `[:, lag_lo : lag_hi + 1]`, 즉 lag 268까지뿐이고, 순환 자기상관은 nfft >= frame_len + lag_hi = 935이면 그 lag에서 alias가 없다. 블록(512 프레임)마다 2048점 rfft와 irfft, 1025 bin 복소 곱을 한다.
- **제안**: `nfft = int(2 ** np.ceil(np.log2(frame_len + lag_hi)))`로 바꾼다: 667 표본 프레임이면 1024, 기본 400 표본 프레임이면 668 -> 1024로 지금과 같다. 같은 측정에서 `scipy.fft.rfft/irfft`(행 방향 SIMD) 변형도 함께 재되, 둘 다 E2로 취급한다.
- **기대 효과**: FFT 길이 절반으로 블록 CPU의 30 % 안팎(약 1 s/오디오 시간, 1 thread 기준)은 타당하나 wall로는 거의 0이다: GPU 실행에서 prosody는 child 안이고, inline 실행에서도 `_whole_file_tracks`는 GIL에 묶인 voice-quality thread(60분 profile 23.5 s) 옆에서 도는 5.6 s라 critical path가 아니다. 4 thread 블록 실행에서는 벽시계 절감이 0.3-0.5 s/시간을 넘기 어렵다. (분석가 원추정: FFT와 복소 곱이 블록 시간의 약 70 %라고 보면 f0_track의 30-35 %, profile 4.4 s/60분에서 약 1.3-1.5 s/오디오 시간이다. 측정 필요.; 근거 유형: 정적 추정)
- **무손실 근거**: 수학적으로 같은 자기상관이지만 변환 길이가 달라 r이 반올림 수준(상대 1e-15 안팎)으로 달라진다. 뒤집힐 수 있는 결정은 peak 비교(`inner > seg[:, :-2]`), 0.85 후보 선택과 argmax, `clarity >= 0.6`, f0의 소수 2자리 반올림 경계다. 이를 배제하려면 corpus에서 voiced와 후보 index의 완전 동일을 확인해야 한다.
- **잃을 수 있는 것**: 출력 규칙 (1)에 걸릴 수 있다: 프레임 하나라도 voiced나 반올림된 f0가 바뀌면 기각한다. R134가 bit 동일로 채택한 함수를 E2로 바꾸는 것이므로 A/B와 사용자 승인 없이 적용하지 않는다.
- **검증 방법**: 현재 함수를 reference로 두고 EN2002a 10분과 quick suite 전체에서 voiced, 후보 lag index의 `array_equal`, f0의 rtol 1e-9, 최종 JSON의 f0 관련 필드 차이 0개를 확인한다. f0_track 타이머를 1 thread와 4 thread에서 잰다.
- **선행 기록**: R134, R55 (scipy.fft 2-D rfft의 마지막 bit 차이) (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 과대 · 손실 가능 · 판정 조건부(E3). 수학은 맞다: 667 표본 프레임을 1024로 변환하면 lag 358부터 alias가 생기고 읽는 lag은 268까지라 겹치지 않으며, 기본 400 표본 프레임은 지금도 1024다. 그러나 변환 길이가 달라 r이 마지막 bit 수준으로 바뀌고, 프레임마다의 결정(`inner > seg[:, :-2]`, 0.85 후보와 argmax, clarity >= 0.6, f0의 소수 2자리 반올림)이 60분에 36만 프레임 × 238 lag에 걸려 있어 뒤집힘을 구성상 배제할 수 없다. 정수 주기의 합성음처럼 이웃 lag 값이 수학적으로 같은 신호에서는 반올림 잡음이 비교 결과를 정한다. R134가 bit 동일로 채택한 함수를 내려놓는 변경이고 wall 이득이 거의 없으므로 우선순위는 낮다. 채택하려면 corpus 전체에서 voiced와 후보 index의 array_equal, 최종 JSON의 f0 관련 필드 차이 0개, 사용자 승인이 모두 필요하다. scipy.fft 변형도 같은 E2다(R55).

### 6.4.6 기각 · 중복



- LXS-02 · frame_signal이 호출마다 전체 파일 float64 패딩 사본을 만든다: 런당 7회, prosody 204행과 207행은 같은 프레이밍 → **DSP-02**에 병합(같은 변경).
- LME-15 · LevelMeter._true_peak가 PAD 프레임을 남기려고 블록 전체를 연결 복사한다 → **DSP-11**에 병합(같은 변경).

## 6.5 화자 분리 (diarization)

### 6.5.1 알고리즘 분석

**[DIA] 화자 분리**

**DIA: diarization 알고리즘 분석**

읽은 범위는 `pipeline/stages/diarization.py` 전체(822줄)와 `_tmimport.py` 전체다. pyannote.audio와 lightning 소스는 `.venv` 밖에서 읽을 수 없어, 그 내부에 대한 서술은 4.0 소스에 대한 기억에 근거한 가정이며 해당 항목마다 표시했다.

변수: T 오디오 초, S 화자, D diarization 구간, R 음성 영역, C pyannote chunk(10 s 창, 1 s 간격이라 C는 약 T−9; 회의 5분에서 285), n simple 창(0.25 s hop, 음성 1초당 약 4개), m = min(n, 3000).

**pyannote 경로**
- **`Diarization.prefetch` (95-131)**: ingest 직후 main에서 `FRONT_LOADS`를 잡고 thread에서 `_load_pyannote_pipeline`을 돌린다. 프로세스당 1회이고 비용은 import chain 7.8 s와 load 약 1.4 s다(GIL 구속). 이것이 프런트 14.26 s의 임계 경로다.
- **`_load_pyannote` (224-259)**: thread를 join하고 경고를 재생한다. pipeline은 stage 인스턴스에 캐시되며, 인스턴스는 `stages/__init__.py:24`의 모듈 수준 객체라 같은 프로세스의 다음 run도 재사용한다.
- **`_embeddings_per_chunk` (354-418)**: chunk마다 crop 1회와 mask 준비(`nan_to_num` 2회, 화자별 `np.sum`)를 하고, `embedding_batch_size`개씩 ResNet을 1회 통과시킨다. 시간은 O(C)다. 회의에서 18 batch x 173 ms = 3.12 s로 run 3.8 s의 82 %이며, 오디오 1분당 약 0.65 s다. batch마다 `.cpu()` sync가 1회 있다. 마지막 batch는 첫 chunk의 복사로 채운다. 메모리는 batch당 waveform 약 10 MB다.
- **pyannote 내부 (가정)**: segmentation O(C) 0.47 s, reconstruct 0.13 s(프레임별 Python loop로 추정, O(T)), VBx 0.03 s. VBx의 AHC 초기화가 `linkage(centroid)`라면 활성 embedding 수 E(1.5C-3C)에 대해 시간과 메모리가 O(E^2)이다. 100분에서 E가 9-15천이면 pdist만 0.3-0.9 GB가 된다. 이것이 긴 파일에서 유일하게 의심되는 초선형 항이며 측정된 적이 없다.
- **`_run_pyannote` (445-476)와 `relabel_by_first_appearance` (482-492)**: `itertracks`가 이미 정렬된 순서로 주는데 `sort`를 하고, relabel이 `sorted`를 한 번 더 한다. O(D log D)가 3회이고 `DiarSegment`를 2D개 만든다. D가 작아 ms 미만이다.
- **`ahead` / `_tf32_off` (133-143, 263-277)**: O(1)이다. load의 성패와 무관하게 TF32를 끈다.

**simple 경로 (model-free 전용)**
- **`_window_features` (613-640)**: 창마다 `estimate_f0_hz`(24 프레임 x n_fft 2048의 rfft와 irfft)와 `mfcc`(48 프레임 x n_fft 512)를 부른다. O(n)이다. 노트북 profile(60분, 12,264 창, 참고용): 10.5 s 중 f0 6.8 s, mfcc 3.3 s, 창마다 다시 만드는 `_dct_matrix` 0.33 s다. 인접 창이 50 % 겹쳐 MFCC 프레임의 약 46 %를 두 번 계산한다.
- **`choose_speaker_count` (693-726)**: Ward `linkage`는 시간과 메모리가 O(m^2)이다. m이 3000 이하로 묶여 pdist 36 MB(작업 사본 포함 약 72 MB)이고, 음성 12.5분 이후로는 T와 무관한 상수다. 이어서 최대 4(k_hi+1) = 28개의 cut마다 `fcluster`와 `_evaluate_cut`을 돌린다(O(k·m + 쌍·m·d)). profile에서 창 특징과 mode filter를 뺀 나머지 전체가 0.24 s 이하다.
- **배정 (782-783)**: O(n·k·d)다.
- **smoothing과 병합 (794-813)**: 영역마다 `np.where(region_ids == ri)`를 두 번 돌려 O(R·n)이다(형식상 T^2). `_mode_filter_labels`는 위치마다 `np.unique`를 부른다(60분에 0.257 s).

**뒤 stage와의 관계**
`ctx.diar_segments`는 (start, end)로 정렬된 리스트인데, align·audio_events·speaker_stt·interaction·assemble이 매번 전체를 훑거나(`_overlap_by_speaker` O(호출 x D), profile 60분에 588만 회) 화자별 span·합·overlap을 다시 만든다(`Context.overlap_spans`, `speaker_spans`, `speaker_ids`는 캐시가 없다). diarization이 색인을 한 번 만들어 주면 이 항들이 사라진다.

**비용 집중**
GPU 모드에서는 import chain과 load 대기(약 3.8 s)와 ResNet(3.1 s)에 몰린다. model-free에서는 창 특징의 FFT에 몰린다.

### 6.5.2 후보 요약표

| ID | 제목 | 상태 | 영향 | 정확성 | 공수 | 우선순위 | 기대 효과 |
|---|---|---|---|---|---|---|---|
| LGP-02 | pyannote와 LID ECAPA가 쓸모가 끝난 뒤에도 Granite 피크 구간에 상주한다 (reserved 134 MB 이내) | 채택 후보 | A | E0 | S | P0 | 시간 이득은 0이고 메모리만이다. 두 모델의 fp32 크기를 파라미터 수로 추정하면 ECAPA 약 85 MB + pyannote 약 33 MB = 약 118 MB이며, peak CUDA 감소는 최대 그만큼(4836 MB의 약 2.4 %)이다. 등록부… |
| DIA-03 | diarization이 구간 색인(정렬된 start, 누적 최대 end, 화자별 span·합, overlap)을 한 번 만들어 Context에 싣고 뒤 stag… | 채택 후보 | A | E0 | M | P0 | 노트북 profile의 4.37 s는 cProfile 포함값이라 실제는 60분(D 약 720)에 약 2 s로 본다. 실제 회의는 D가 5분에 146개(60분 약 1,750개)라 단어 수 x D가 60분에 약 1,500만 회, 100분에 약 4,600… |
| DIA-04 | 같은 파일을 다시 분석할 때 쓰는 diarization 결과 디스크 캐시(파일 stat + 모델 + 설정 key): hit이면 pyannote import, l… | 채택 후보 | A | E1 | M | P0 | 재실행 hit에만 해당한다. 상한은 pyannote run 3.8 s + main의 대기 약 4 s = 7.8 s이지만 그 뒤에 숨어 있던 STT import(transformers 3.27 + Whisper modeling 0.56 s)가 VAD,… |
| DIA-05 | simple backend: 같은 길이의 창을 block으로 묶어 f0와 MFCC를 한 번에 계산하고 block을 `dsp.run_blocks` thread에 … | 채택 후보 | A | E1 | M | P0 | profile 60분 10.48 s 중 FFT 약 6.5 s는 일의 양이 그대로라 thread 4개로 약 1.8-2.2 s, 창당 overhead 약 3.5-4 s(f0 self 1.41 + mfcc self 1.59 + dct 0.33 + loop… |
| DIA-01 | pyannote community-1 추론을 in-house port로 옮겨 pyannote.audio import chain(7.8 s)을 프런트 임계 경로에… | 채택 후보 | A | E1 | XL | P1 | 상한은 pyannote 전용 GIL 작업량이다. chain 7.8 s 중 torch 1.20, sympy 0.65, networkx 0.34, pandas 0.46은 torch._dynamo와 transformers 쪽으로 옮겨갈 뿐이고(R7, R8… |
| DIA-06 | simple backend: 창마다 다시 만드는 상수(`_dct_matrix`, `np.hamming`, 프레임 index 격자, n_fft)를 lru_cach… | 채택 후보 | B | E0 | XS | P1 | `_dct_matrix` 12,264회 0.328 s(노트북 profile 60분)에 hamming, index 격자 2개, n_fft 계산 약 30-35 µs x 12,264 = 약 0.4 s를 더해 60분당 0.5-0.7 s(profiler 포함… |
| DIA-02 | pyannote load 중 lightning `load_from_checkpoint`의 `inspect.stack()` 2회(0.58 s, realpath 0… | 채택 후보 | B | E0 | S | P1 | R29의 분해(1.16 + 1.17 + 0.58 = 2.91 s)가 이미 합계 2.78 s를 넘으므로 realpath 0.38 s는 inspect.stack 0.58 s 안의 값이고, 상한은 0.9 s가 아니라 0.58 s(profiler 포함, n… |
| DIA-07 | pyannote reconstruct(회의 0.13 s, T에 선형)의 프레임별 Python loop와 버려지는 exclusive diarization을 확인하… | 채택 후보 | B | E1 | S | P1 | 상한은 reconstruct 0.13 s(회의)다. 프레임 약 17,600개에 프레임당 2-3 µs로 보면 loop가 호출당 0.04-0.06 s이고 exclusive용으로 두 번 돌면 0.08-0.12 s라 대부분일 수 있으나 추정이다. T에 선형… |
| DIA-12 | simple backend: smoothing과 구간 병합의 영역별 `np.where`(O(R·n))와 위치별 `np.unique`를 경계 배열과 배열 비교로 … | 채택 후보 | B | E1 | S | P1 | `_mode_filter_labels` 0.257 s(profile 60분, `np.unique` 약 1.1만 회)가 거의 사라지고 `np.where` 570 x 2회 x 약 15 µs = 약 17 ms와 병합 loop 수 ms가 더해져 60분당 약… |
| DIA-13 | simple backend: f0 자기상관의 n_fft 2048을 1024로 줄이면 FFT가 절반이지만 E2다 (결정이 뒤집힐 수 있어 증명 없이는 불채택) | 채택 후보 | B | E2 | XS | P2 | f0의 FFT는 12,264 x 2회로 약 5.2 s(`_raw_fft` 6.78 s x 36,792/38,200 x 점 수 비중 80 %)이고 절반이 약 2.6 s다. 아래 guard(top-2 partition 약 30-40 µs/창)를 빼면 6… |
| LGP-09 | pyannote embedding: 다음 batch의 H2D(pinned, non_blocking)와 fbank를 현재 batch의 `.cpu()` 전에 que… | 채택 후보 | B | E1 | M | P2 | fbank 0.36-0.39 s는 22회 값이고 loop 안은 18회이며 첫 batch는 겹칠 수 없으므로 상한은 약 0.38 x 18/22 x 17/18 + crops 0.04 = 약 0.33 s다. fbank timer 중 GPU 대기분은 겹쳐도… |
| DIA-11 | simple backend: 50 % 겹치는 인접 창의 MFCC 프레임(창당 48개 중 22개)을 재사용한다 | 채택 후보 | C | E2 | M | P3 | mfcc 3.29 s 중 frame 수에 비례하는 부분은 rfft, abs, hamming 곱, fancy index의 약 1.3-1.4 s뿐이고(self 1.59의 대부분과 dct 0.33은 그대로), 46 %인 약 0.6 s에서 창당 보관, 복사… |
| DIA-14 | `_embeddings_per_chunk`의 chunk별 mask 준비(nan_to_num 2회, 화자별 np.sum loop)를 batch 단위 배열 연산으로… | 채택 후보(검증 미완) | C | E1 | XS | P2 | 회의에서 약 10-20 ms(285 x 약 40-70 us 추정), 오디오 1분당 2-4 ms다. DIA-10과 함께 CPU 준비 구간을 줄인다. |
| DIA-18 | `_run_pyannote`의 `segments.sort`와 `DiarSegment` 이중 생성은 `relabel_by_first_appearance`가 다시 … | 채택 후보(검증 미완) | C | E0 | XS | P2 | 수십 us에서 100분 파일의 약 1 ms 수준이다. 코드 정리에 가깝다. |
| LXS-09 | simple 화자분리의 mfcc가 창마다 DCT 행렬과 Hamming 창을 다시 만든다 (mel_filterbank만 캐시됨) | 채택 후보(검증 미완) | C | E0 | XS | P2 | model-free 60분에서 약 0.33 s(프로파일 실측 누적), 즉 오디오 1분당 약 5.5 ms다. pyannote 백엔드에서는 0이다. |
| DIA-15 | pyannote pipeline 가중치(약 33 MB 추정)가 run 뒤에도 STT 내내 GPU에 남는다: 단일 파일 실행에서는 run 직후 내려 VRAM 여유… | 채택 후보(검증 미완) | C | E0 | S | P2 | STT 동안 CUDA 약 33 MB(ResNet34 약 6.6 M과 segmentation 약 1.5 M 파라미터의 fp32, 추정)에 cuDNN 작업 버퍼가 있다면 그만큼이다. 비용은 `.to()` 왕복 수십 ms다. 측정 필요. |
| DIA-16 | GPU 실패 후 CPU로 내린 pyannote pipeline이 같은 프로세스의 이후 모든 파일에서 CPU에 머문다 | 채택 후보(검증 미완) | C | E0 | S | P2 | 한 프로세스에서 여러 파일을 돌리는 경우에만 해당한다. GPU 실패가 한 번 난 뒤의 파일마다 CPU diarization과 GPU diarization의 차이(파일 길이에 비례, 미측정)를 되찾는다. 단일 파일 CLI에는 영향이 없다. |
| DIA-17 | `ahead`가 load의 성패와 무관하게 TF32를 꺼서, pyannote가 실패하거나 CPU로 떨어진 run에서 language ID가 prefetch 유무… | 채택 후보(검증 미완) | C | E0 | S | P2 | 시간 이득은 없다. 저하 경로(pyannote 가중치 없음, GPU 이동 실패)에서 `diarization.prefetch` on/off 간의 출력 차이(language confidence 약 1e-5 수준)가 없어진다. |
| LGP-15 | ECAPA 결과의 5번째 자리가 pyannote 실행 여부에 따라 달라진다 (TF32 전역 상태 상속) | 채택 후보(검증 미완) | C | E2 | XS | P3 | 속도 이득은 없다(ECAPA는 launch-bound). 같은 오디오의 language / accent confidence가 backend 조합과 무관해진다. |
| DIA-09 | 세 local speaker의 mask가 모두 0인 chunk는 ResNet을 돌리지 않고 상수 행으로 채운다 | 조건부(E3) | C | E3 | M | X | 산술(173 ms / 16 = chunk당 10.8 ms, 무음 1분당 약 0.65 s)은 맞지만 quick suite 6개 항목에서는 0이다. 10 s 넘는 무음이 긴 녹음에서만 이득이 있어 일반 파일 기준으로는 C, 무음이 많은 긴 파일에서만 B… |
| DIA-08 | embedding fbank를 batch의 합집합 구간에서 한 번 계산해 chunk별로 잘라 쓴다 (centering 이전 단계만 공유) | 기각 | C | E2 | M | - | fbank 시간이 연산량 비례일 때만 최대 약 0.3 s인데, 등록부는 이 시간을 host 쪽 값으로 적고 있어 launch 구속일 가능성이 높고 그 경우 이득은 0에 가깝다(자르기 연산이 늘어 오히려 손해일 수 있다). LGP-09가 채택되면 같은… |
| DIA-10 | embedding batch의 `.cpu()` read-back을 한 batch 늦춰 다음 batch의 CPU 준비를 GPU 실행과 겹친다 | 중복 | C | E0 | S | - | 겹칠 수 있는 것은 crop(측정 0.04 s, 285회)과 mask 준비(추정 0.01-0.03 s)뿐이고 vstack과 H2D는 launch에 속해 겹치지 않으므로 quick meeting 0.05-0.07 s, 오디오 1분당 약 0.01 s다.… |

상태별: 채택 후보 12, 채택 후보(검증 미완) 7, 조건부(E3) 1, 기각 1, 중복 1 (합계 22)

### 6.5.3 채택 후보 상세 (영향 S · A · B)

#### LGP-02 · pyannote와 LID ECAPA가 쓸모가 끝난 뒤에도 Granite 피크 구간에 상주한다 (reserved 134 MB 이내)
- **등급**: 영향 A · 정확성 E0 · 공수 S · 우선순위 P0 · 분류 memory-vram · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/diarization.py:89-93,235-259,322; src/audioanalizer/pipeline/stages/language_id.py:75-77,109-118; src/audioanalizer/pipeline/runner.py:62-85,281-282; src/audioanalizer/pipeline/stages/__init__.py:20-26`
- **현재 동작**: `Diarization._pyannote_pipeline`과 `LanguageId._classifier`는 각 단계가 끝난 뒤에도 cuda에 남는다. 이후 단계는 이 모델들을 쓰지 않는다. Granite load 직전 reserved가 134 MB(registry 3.5)이고 그 대부분이 이 두 모델(fp32)이다. run 피크(4797-4836 MB)는 바로 이 구간에서 생기며 규칙상 여유는 90-171 MB다.
- **제안**: runner가 STT 단계의 `_freeze_gc()`(runner.py:281) 이전에 front 모델을 카드에서 내린다. 단일 파일 CLI는 참조를 버린다(`_pyannote_pipeline = None`, `_classifier = None`). freeze 전의 `gc.collect()`가 cycle까지 회수하고 블록은 캐시로 돌아가 Whisper load가 재사용한다. 라이브러리 경로(다파일)는 `pipeline.to(torch.device("cpu"))`, `clf.mods.to("cpu")`로 park하고 다음 사용 때 되돌리며 `_pyannote_device`도 함께 갱신한다. freeze 뒤에 버리면 frozen cycle이 회수되지 않으므로 순서가 중요하다.
- **기대 효과**: 시간 이득은 0이고 메모리만이다. 두 모델의 fp32 크기를 파라미터 수로 추정하면 ECAPA 약 85 MB + pyannote 약 33 MB = 약 118 MB이며, peak CUDA 감소는 최대 그만큼(4836 MB의 약 2.4 %)이다. 등록부에서 '134 MB'는 찾지 못했고(확인 불가), peak 지표가 reserved 기준이면 감소가 1:1이 아닐 수 있어 STT 시작 시점 `memory_allocated`와 두 peak의 측정이 먼저다. (분석가 원추정: 피크 CUDA가 최대 약 120-134 MB 내려간다(4836 -> 약 4.71 GB, 2.5 %). 두 모델의 allocated 크기는 STT 시작 시점 `memory_allocated`로 측정이 필요하다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 두 모델은 이후 단계에서 호출되지 않는다. 버리거나 옮겨도 남은 계산의 입력과 kernel은 같다.
- **잃을 수 있는 것**: park 경로는 D2H 약 120 MB(수십 ms 추정)와 host RAM +120 MB가 든다. 버리는 경로는 다파일 프로세스에서 재로드(pyannote 1.4 s, ECAPA 0.3 s)를 유발하므로 CLI 단일 파일에만 쓴다. GPU 실패 뒤 CPU 재시도 경로(diarization.py:200-222)의 device 판단을 깨지 않아야 한다.
- **검증 방법**: quick suite 6항목 출력 동일. 회의 item의 피크 CUDA와 STT 시작 시점 allocated를 비교한다. 다파일 테스트로 두 번째 run의 diarization, LID 출력 비트 동일을 확인한다.
- **선행 기록**: R107 (headroom 90-171 MB가 Granite row 수를 묶는다는 기록). 상주 모델 해제는 없음 (검증: 일부 선행)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 상주는 사실이다: stage 객체가 module 수준 `DEFAULT_STAGES`에 있고 runner.py:69-72 주석(opt-gc-n18c)이 VAD, language ID, pyannote가 프로세스 내내 남는다고 적으며, `_classifier`와 `_pyannote_pipeline`을 뒤 stage가 읽지 않음을 Grep으로 확인했다(ecapa에 module 캐시 없음). `ROW_BUDGET`은 상수(160 MiB)라 여유 메모리가 늘어도 Granite 행 수가 바뀌지 않고 `_trim_cuda_cache`도 결과에 영향이 없어 출력은 E0이다. 손실 경로는 속도다: 버리면 같은 프로세스의 다음 파일이 pyannote 1.4 s와 ECAPA 0.3 s를 다시 load하고, park(`.to(cpu)` 왕복)는 파일마다 D2H/H2D와 host RAM +118 MB가 들어 규칙 (3)에 걸린다. 따라서 명시적 단일 run 신호가 있는 CLI에서만 버리고 라이브러리 경로는 지금 그대로 둔다(park는 기본으로 넣지 않는다). 버리는 위치는 `_freeze_gc`의 기존 `gc.collect()` 바로 앞이어야 한다(`get_embeddings` bound method가 cycle을 만들고, freeze가 꺼진 경우 full collect를 새로 넣으면 느려진다). `_pyannote_key`, `_pyannote_device`, `_classifier_key`도 함께 비운다. R10의 FRONT_RELEASE가 이것과 같은 시도인지는 확인하지 못했다(import 순서 실험으로 보인다). DIA-15(pyannote만)는 이 항목의 부분집합이다. 검증은 quick suite 출력 동일, fresh CLI wall 비증가, 같은 프로세스 두 번째 run의 출력 동일이다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 없을 것으로 예상(테스트 필요). 독립 추정: 시간 이득은 0이고 메모리만이다. fp32 가중치는 ECAPA(VoxLingua107) 약 2,100만 파라미터 x 4 = 약 85 MB, community-1의 segmentation 약 6 MB + ResNet34 약 27 MB = 약 33 MB로 합계 약 118 MB이며, peak CUDA는 최대 그만큼(4836 MB의 약 2.4 %) 내려간다. '134 MB'는 등록부에서 찾지 못했다(확인 불가). bench의 peak가 torch 통계가 아니라 전용 GPU 메모리 기준으로 보이므로(src와 bench에 `max_memory_*` 호출 없음) 감소는 1:1이 아닐 수 있고 실측이 필요하다. 출력은 E0이다: `_classifier`와 `_pyannote_pipeline`은 자기 stage 밖에서 읽히지 않고(Grep 확인), `ROW_BUDGET`은 상수이며 여유 메모리를 읽어 결정하는 코드는 `_trim_cuda_cache`뿐이다. 그러나 `_trim_cuda_cache`는 reserved - allocated가 512 MiB를 넘을 때 `empty_cache`를 부르므로, 118 MB를 먼저 풀면 이 호출이 일어나는 시점이 달라져 결과는 같아도 시간이 어느 쪽으로든 움직일 수 있어 fresh CLI wall의 A/B가 필요하다. park 경로는 기각해야 한다: `DEFAULT_STAGES`는 module 수준 단일 객체라 같은 프로세스의 다른 run이 쓰는 중인 pipeline을 `.to(cpu)`로 옮기면 그 run이 깨지고, 파일마다 왕복 복사와 host RAM +118 MB가 든다. 참조를 버리는 쪽만, 명시적 단일 run 신호(새 인자, 기본값은 유지)가 있는 CLI에서만 쓰며, bench처럼 한 프로세스가 여러 파일을 돌면 파일마다 재로드 약 1.7 s가 붙는다. `get_embeddings`의 bound method가 cycle을 만들므로 `_freeze_gc`의 `gc.collect()` 앞에서 버려야 하고, freeze가 꺼진 경우 새 full collect를 넣지 않으며, hook의 예외는 삼켜야 한다. lightning이나 pyannote의 전역 참조가 모델을 붙잡으면 이득이 0이 될 수 있다(손실은 아니다). R10의 FRONT_RELEASE는 `FRONT_LOADS` lock의 해제 시점 실험이지 모델 해제가 아니므로 선행 기각 사례가 아니다.

#### DIA-03 · diarization이 구간 색인(정렬된 start, 누적 최대 end, 화자별 span·합, overlap)을 한 번 만들어 Context에 싣고 뒤 stage의 전체 훑기를 없앤다
- **등급**: 영향 A · 정확성 E0 · 공수 M · 우선순위 P0 · 분류 algorithmic-complexity · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/pipeline/stages/align.py:109-116,194-210 (주 비용); src/audioanalizer/pipeline/base.py:168-170,182-212; src/audioanalizer/pipeline/stages/audio_events.py:239-246,310; src/audioanalizer/pipeline/stages/speaker_stt.py:438,590-591; src/audioanalizer/pipeline/stages/interaction.py:133-137; src/audioanalizer/pipeline/stages/assemble.py:65,173-176; src/audioanalizer/pipeline/stages/diarization.py:193,482-492; src/audioanalizer/pipeline/runner.py:159-161`
- **현재 동작**: `relabel_by_first_appearance`가 (start, end)로 정렬된 리스트를 주지만(484) 뒤 stage는 이 성질을 쓰지 않는다. `align._overlap_by_speaker`는 호출마다 D개 전부를 훑고(노트북 profile 60분: 8,167회 호출에 `_overlap` 5,881,263회, 누적 4.37 s), `audio_events.speakers_active`와 `speaker_stt._diarized`도 같은 형태다. `Context.speaker_ids`, `overlap_spans()`, `speaker_spans()`는 호출마다 다시 계산하고(`speaker_spans(exclude_overlap=True)`는 매번 `overlap_spans()`를 부른다, base.py:212), interaction:135와 assemble:173은 화자별 합을 O(S·D)로 다시 낸다.
- **제안**: `Diarization.__call__`이 `ctx.diar_segments`를 정한 직후 한 번, 또는 `diar_segments` 대입 시 무효화되는 lazy cache로 Context에 색인을 둔다: `starts`(정렬된 리스트), `cummax_end`(end의 누적 최댓값, 비감소), 화자별 (start, end) 리스트(리스트 순서 유지), `speaker_ids`, 화자별 길이 합(리스트 순서로 누적), union span, overlap span. `window(a, b)`는 `lo = bisect_right(cummax_end, a)`, `hi = bisect_left(starts, b)`를 주고 호출부는 `diar[lo:hi]`만 같은 순서로 돈다. align.py:63의 `diar`가 `ctx.diar_segments` 그대로일 때 적용한다. 소비 쪽 수정은 각 stage 단위의 작업이다.
- **기대 효과**: 노트북 profile의 4.37 s는 cProfile 포함값이라 실제는 60분(D 약 720)에 약 2 s로 본다. 실제 회의는 D가 5분에 146개(60분 약 1,750개)라 단어 수 x D가 60분에 약 1,500만 회, 100분에 약 4,600만 회가 되어 수 초에서 십수 초(반복당 약 0.4 µs 추정)이고 이 항이 O(단어 x (log D + 겹침))로 줄어든다. quick meeting은 약 0.05 s 이하다. (분석가 원추정: align의 O(호출 x D) 항이 O(호출 x (log D + 겹치는 구간 수))가 된다. profile 60분에서 `_overlap_by_speaker` 누적 4.37 s가 거의 사라진다(align 단위의 발견과 같은 항이므로 중복 계산하지 않는다). quick meeting(D=146)에서는 ms 수준이다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 제외되는 구간은 start >= b 이거나 end <= a 라서 overlap이 0 이하이고, 지금도 `if ov > 0.0`(audio_events는 `o > _EPS`)에서 더해지지 않는다. 남은 구간은 같은 순서로 더하므로 합의 비트가 같다. 화자별 합과 span도 리스트 순서를 유지한다.
- **잃을 수 있는 것**: `diar_segments`를 제자리에서 수정(append, 필드 변경)하는 코드나 test가 있으면 cache가 낡는다. 대입 시 무효화와 길이 검사가 필요하다. `copy.copy`한 Context(`_BESIDE`)와 child process로 넘기는 필드 목록(`child_reads`)에 색인이 따라가는지 확인해야 한다.
- **검증 방법**: equivalence test: 무작위 구간(겹침, 동률 start, 길이 0 포함)에 대해 색인 경로와 전체 훑기 경로의 `_overlap_by_speaker`, `speakers_active`, `overlap_spans`, 화자별 합이 `==`로 같아야 한다. model-free 60분 합성 run의 JSON이 동일해야 하고 align stage timer를 본다.
- **선행 기록**: R138 (interaction의 all-pairs만 다룸), R144 (subtract_spans 수정) (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 코드 사실은 모두 맞다(assemble.py:173-176은 interaction이 돌지 않았을 때의 fallback일 뿐이다). 제외되는 구간은 overlap이 0 이하라 지금도 더해지지 않으므로 합의 순서와 dict 삽입 순서가 그대로다. 손실 시나리오는 Context에 lazy cache를 두는 쪽에 있다: runner.py:161의 `given = dict(vars(self.own))`가 stage 시작 시 필드 값을 찍어 두므로 _BESIDE stage 안에서 cache가 생기면 '바뀐 필드'로 잡힐 수 있고, DiarSegment는 mutable dataclass이며 tests/test_prosody.py:293은 제자리 append를 한다. 따라서 Context cache 대신 `align_segments` 진입 시(그리고 필요한 stage 호출마다) 지역 색인을 만들고, start가 비감소인지 O(D)로 확인해 아니면(tests/test_align.py:13처럼 임의 리스트) 전체 훑기로 가는 guard를 권한다. `speaker_ids`, `overlap_spans` cache는 ms 수준이라 빼도 된다. `nearest_speaker`(align.py:201, 겹침 없는 단어)와 `_best_match`, `_cover_ratio`는 여전히 O(D)이므로 적용 뒤 남는 항을 60분 model-free run으로 다시 잰다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 없을 것으로 예상(테스트 필요). 독립 추정: quick suite에서는 0에 가깝다: 회의 항목은 DiCoW가 화자를 붙인 segment라 align.py:348에서 `_assign_words`를 건너뛰고, 나머지 항목은 D가 작다. 노트북 profile 60분은 5,881,263회 x 실제 약 0.25-0.3 µs(cProfile 0.74 µs의 1/3) = 약 1.5-1.8 s다. DiCoW가 돌지 않는 긴 회의(비영어, gate off)는 단어 약 9,000 x D 약 1,750 = 1,575만 회 x 0.25-0.3 µs = 60분에 약 4-5 s, 100분(1.5만 x 2,900 = 4,350만 회)에 약 11-13 s로 추정한다. MSI 실측은 없다. 가장 강한 반론은 적용 범위다: 영어 회의는 speaker_stt가 화자를 붙인 segment가 align.py:348에서 그대로 통과하므로, 첫 검증자가 '실제 회의 수 초-십수 초'라고 본 이득은 비영어 회의, DiCoW가 꺼진 run, model-free에만 생긴다. 구간 색인 자체는 안전하다: 빠지는 구간은 overlap이 0 이하라 `ov > 0.0`, `o > _EPS`, `_diarized`의 조건을 지금도 통과하지 못하고 남는 구간은 같은 순서로 더하며, NaN이나 뒤집힌 단어 시간에서도 두 경로 모두 아무것도 더하지 않는다. 손실 경로는 Context cache 쪽이다: tests/test_prosody.py:293이 `diar_segments`에 제자리 append를 하고, runner.py:185-187의 `_Beside.join`은 stage 중에 바뀐 필드를 되돌려 쓰며, child process에는 필드 목록만 넘어간다. 따라서 Context에 싣지 말고 `align_segments` 등 호출마다 지역 색인을 O(D)로 만들고, start가 비감소가 아니면(tests/test_align.py:13의 임의 리스트) 전체 훑기로 가는 guard가 필수다. `speaker_ids`, `overlap_spans`, 화자별 합 cache는 ms 수준이라 뺀다. `nearest_speaker`(겹침 없는 단어마다)와 `_cover_ratio`는 O(D)로 남으므로 align 항이 전부 사라지지는 않으며, 무작위 구간(동률 start, 길이 0, 겹침)에서 `==` 비교 test와 60분 model-free JSON 동일 확인이 필요하다.

#### DIA-04 · 같은 파일을 다시 분석할 때 쓰는 diarization 결과 디스크 캐시(파일 stat + 모델 + 설정 key): hit이면 pyannote import, load, run을 모두 건너뛴다
- **등급**: 영향 A · 정확성 E1 · 공수 M · 우선순위 P0 · 분류 caching · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/diarization.py:95-143,160-178,235-259,445-476; src/audioanalizer/_pkgmap.py:32; src/audioanalizer/pipeline/runner.py:88-127`
- **현재 동작**: 같은 오디오를 다시 분석해도(bench 재실행, 뒤 stage 설정만 바꾼 재분석) pyannote chain 7.8 s, load 1.4 s, run 3.8 s를 매번 낸다. 등록부는 'plain twice is bit-identical'(R62)이라 결과가 결정적이라고 적는다. 디스크 캐시는 pkgmap과 tfimport에만 있다.
- **제안**: `cache_dir()` 아래 `diar-<key>.json`에 `_run_pyannote`의 (start, end, label) 목록과 confidence를 저장한다. key는 입력 파일의 절대 경로·크기·mtime_ns, ingest 결과의 길이와 sample rate, `cfg.model`의 snapshot 폴더 이름과 가중치 파일 stat, pyannote·torch 버전, device와 GPU 이름, `min/max_speakers`, `embedding_per_chunk`, diarization.py의 형식 tag다. `prefetch`가 thread를 띄우기 전에 hit을 확인해 load 자체를 시작하지 않는다. hit일 때는 pyannote가 남기는 프로세스 상태를 재현한다: CUDA에서 TF32 off, `pipeline_info.diarization`의 버전은 `importlib.metadata`로 읽는다. `AUDIOANALIZER_DIAR_CACHE=0`으로 끄고, A/B bench는 항상 끈다.
- **기대 효과**: 재실행 hit에만 해당한다. 상한은 pyannote run 3.8 s + main의 대기 약 4 s = 7.8 s이지만 그 뒤에 숨어 있던 STT import(transformers 3.27 + Whisper modeling 0.56 s)가 VAD, LID와 GIL을 나누며 드러나므로 약 3-5 s로 본다(R3: import는 옮겨질 뿐이다). 첫 실행과 캐시를 끄는 A/B 측정 예산에서는 0이다. (분석가 원추정: 재실행 한정이다. 프런트가 pyannote 구속에서 풀려 항목당 약 4-7 s로 추정한다(diarization stage 7.59 s가 0에 가까워지고 LID가 GIL 경합 없이 2.1 s). 첫 실행은 key 계산과 JSON 쓰기 수 ms만 더한다. 측정 필요.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 저장하는 것은 float의 정확한 표현(repr)과 label이라 hit과 miss의 `diar_segments`가 같다. 뒤 stage 출력이 같으려면 pyannote import와 run의 부수 효과(TF32 off)가 재현되어야 하며, hit과 miss의 전체 JSON 비교로 증명한다.
- **잃을 수 있는 것**: pyannote import의 다른 프로세스 전역 부수 효과가 있으면 뒤 stage의 수치가 5번째 자리에서 달라질 수 있다(R31이 TF32로 본 것과 같은 종류). 드라이버나 cuDNN이 바뀌면 key에 없는 차이가 생길 수 있다. 로컬 디스크에 화자 구간이 남는다(외부 전송 없음). 벤치에서 켜 두면 시간이 왜곡된다.
- **검증 방법**: test: 같은 파일을 두 번 돌려 두 번째 run의 JSON이 처리 시간 필드를 빼고 첫 run과 같아야 하고, 설정이나 파일 mtime이 바뀌면 miss가 되어야 한다. MSI에서 quick suite 6개의 hit과 miss 출력 전체를 비교하고 프런트 timer를 본다.
- **선행 기록**: R1, R2 (디스크 캐시의 선례), R62 (결정성) (검증: 일부 선행)
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 가능 · 판정 가드 조건부 유지. 코드 사실은 맞고 `cache_dir()`은 `_pkgmap.py:32`에 있다. 그러나 R1과 R2는 설치 환경만의 순수 함수를 캐시한 것이고 R62는 같은 기계의 fresh process 3회 동일일 뿐이라, 모델 출력 캐시의 선례로는 약하다. 가장 큰 손실 경로는 stale hit이다: 경로, 크기, mtime key는 OneDrive 동기화나 mtime 보존 편집, Media Foundation decoder 변경(mp4 입력)에서 다른 오디오에 옛 화자 구간을 조용히 붙인다. 그래서 decode된 `ctx.audio`의 내용 hash(stat은 사전 필터로만 쓰고 hash는 후보가 있을 때만 계산해 첫 실행에 비용을 얹지 않는다), ingest 설정, diarization.py source hash, pyannote와 torch와 CUDA와 cuDNN 버전, GPU 이름이 key에 들어가야 하며 driver 변경은 key로 잡히지 않는 잔여 위험이다. fallback 경고가 난 run과 CPU 재시도 결과는 저장하지 않고, 버전 문자열은 `importlib.metadata`가 아니라 miss 때의 값을 저장하며, TF32 off는 miss가 실제로 CUDA에서 돌았을 때만 재현한다(DIA-17, LGP-15와 맞물린다). Whisper sampling은 `manual_seed`로 고정되어 있어(stt_models.py:1138-1144) RNG 소비 차이는 문제가 되지 않는다. pyannote import의 다른 전역 부수 효과는 hit과 miss의 전체 JSON 비교로만 확인된다. 기본값은 off(opt-in)로 두고 bench에서는 항상 끄는 조건에서만 채택할 수 있다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 가능. 독립 추정: 재실행 hit에만 해당하고 첫 실행과 모든 측정 예산(bench는 항상 끈다)에서는 0이다. hit일 때 프런트는 T0 약 2.3 + (VAD 0.8 + LID 2.1 + pyannote chain에서 옮겨오는 약 2.2 s를 더한 STT import 약 6.0 s가 GIL을 차례로 쓰는 약 8.5-9 s) = 약 10.8-11.3 s로 14.26 s보다 약 3-3.5 s 짧고, 지금 pyannote의 GPU run 3.8 s 뒤에 숨어 있던 import가 드러나므로 R4의 전례까지 보면 실현치는 약 2-3.5 s다. finding의 4-7 s는 과대다. 가장 강한 반론은 이득이 재실행에만 있고 acceptance 측정으로 검증되지 않는데 손실 경로는 실재한다는 점이다. stale hit: 경로, 크기, mtime key는 OneDrive 동기화, mtime 보존 편집, Media Foundation decoder 변경에서 다른 오디오에 옛 화자 구간을 붙이므로 decode된 `ctx.audio`의 내용 hash가 key에 있어야 하고, 이 hash는 miss 때도 저장을 위해 계산해야 하므로(100분 384 MB에 약 0.4-1 s) pyannote run 옆의 thread에서 돌려 cold run을 느리게 하지 않아야 한다. hit 경로에서는 `Diarization.prefetch`가 `FRONT_LOADS`를 잡지 않아 `stt-imports`가 VAD, LID 옆에서 자유롭게 도는데, 이는 R6(동시 import가 덜 초기화된 module을 넘김)과 R30(VAD가 느려짐)이 기록한 구성이라 따로 test가 필요하다. `ahead`가 None이 되어 LID가 diarization 뒤로 돌아가므로 hit 쪽이 TF32 off를 stage 시점에 영구히 재현해야 LID confidence가 같고(R31), pyannote import의 다른 전역 부수 효과는 hit과 miss의 전체 JSON 비교로만 확인된다. fallback 경고가 난 run과 CPU 재시도 결과는 저장하지 않고, 버전 문자열은 miss 때의 값을 저장하며, torch 버전, GPU 이름, `embedding_per_chunk`, 가중치 stat, diarization.py 형식 tag를 key에 넣고, driver 변경은 잔여 위험으로 남는다. 사용자 오디오에서 나온 화자 구간이 디스크에 남고 크기 상한이 없으므로 기본값은 off(opt-in)에 삭제 정책을 두는 조건으로만 채택할 수 있다.

#### DIA-05 · simple backend: 같은 길이의 창을 block으로 묶어 f0와 MFCC를 한 번에 계산하고 block을 `dsp.run_blocks` thread에 나눈다
- **등급**: 영향 A · 정확성 E1 · 공수 M · 우선순위 P0 · 분류 vectorization · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/diarization.py:538-562,565-599,613-627; src/audioanalizer/dsp.py:69-92`
- **현재 동작**: `_window_features`가 창마다 `estimate_f0_hz`와 `mfcc`를 따로 부른다(620-627). 노트북 profile(60분, 12,264 창, 참고용): 10.48 s 중 f0 6.77 s(자체 1.41), mfcc 3.29 s(자체 1.59)이고 `_raw_fft`는 호출당 0.18 ms다. 창마다 index 격자, `np.hamming`, `np.append`, float64 변환 2회를 다시 하며 전부 한 thread에서 돈다.
- **제안**: 창을 표본 길이(`int(we*sr) - int(ws*sr)`: 7999, 8000, 8001이 섞인다)별로 묶고 8-16 창씩 block으로 처리한다: `X = audio[starts[:,None] + arange(len)]`를 float64로 한 번 만든다. f0는 (B, 24, 640) 프레임에서 행별 평균 제거, 마지막 축 rfft/irfft(n=2048), 창별 `max(r0)`, 행별 argmax, 창별로 지금과 같은 `np.median` 호출 순이다. MFCC는 축 1 방향 pre-emphasis, (B, 48, 400) x hamming, rfft(n=512), `abs()**2`, 3차원 `spec @ fb.T`(slice마다 같은 48x257 GEMM), log, `mel @ dct.T`, `mean(axis=1)` 순이다. block은 `dsp.run_blocks`로 미리 잡은 (n, 21) 배열의 서로 다른 행에 쓴다. 길이가 드문 창은 지금 함수를 그대로 쓴다.
- **기대 효과**: profile 60분 10.48 s 중 FFT 약 6.5 s는 일의 양이 그대로라 thread 4개로 약 1.8-2.2 s, 창당 overhead 약 3.5-4 s(f0 self 1.41 + mfcc self 1.59 + dct 0.33 + loop 0.13)는 약 0.5-0.8 s가 되어 합계 2.5-3 s, 즉 profiler 기준 약 7 s, profiler 팽창을 빼면 60분당 5-6 s로 추정한다. model-free와 fallback 한정이고 기본 GPU run에서는 0이며, MSI 수치가 없어 측정이 먼저다. (분석가 원추정: FFT 자체는 그대로다. 창당 Python/numpy 호출 overhead(자체 시간 약 3 s 중 일부와 `_dct_matrix` 0.33 s)가 줄고 thread 4개로 나머지가 나뉜다. 60분에서 10.5 s가 3-4 s 수준이 될 것으로 추정한다(profiler 수치 기준, 참고용). 측정 필요.; 근거 유형: 정적 추정)
- **무손실 근거**: 원소마다 연산과 순서가 같다: 마지막 축 평균은 행별 pairwise 합이 같고, FFT는 행별로 독립이며, 3차원 matmul은 slice마다 지금과 같은 모양의 GEMM이다. `mean(axis=1)`의 누적 순서와 FFT의 행 독립성은 test로 증명해야 한다. 어느 하나라도 비트가 다르면 그 단계만 창별 호출로 남긴다.
- **잃을 수 있는 것**: block 임시 배열이 thread당 약 15-30 MB(B=8-16)라 model-free peak RAM의 +10 % 한도를 넘을 수 있어 B를 한도에 맞춰야 한다. GPU 모드에서 simple은 fallback일 때만 돌므로 이득은 model-free와 fallback에 한정된다. numpy 1.x와 2.x의 FFT 구현 차이는 test가 버전마다 지켜야 한다.
- **검증 방법**: tests/test_speed_equivalence.py 방식: 합성 대화와 무작위 잡음, 길이가 7999/8000/8001로 섞인 영역에서 새 `_window_features`의 (windows, Z)가 지금 것과 `np.array_equal`이어야 하고, `AUDIOANALIZER_CPU_THREADS` 1과 4의 결과가 같아야 한다. model-free 20분과 60분의 diarization stage timer와 peak RAM을 MSI에서 잰다.
- **선행 기록**: 없음 (laptop profile의 지적; `dsp.run_blocks`가 같은 방식의 선례) (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 코드와 profile 수치는 맞다. 손실 시나리오는 세 가지다. (1) `spec @ fb.T`와 `mel @ dct.T`를 `run_blocks` thread 안에서 동시에 부르면 BLAS의 내부 thread 분할이 달라질 수 있고, R57이 이 프로젝트에서 GEMM 행 구성에 따라 비트가 달라진 실례를 남겼다. 따라서 thread에는 FFT와 원소별 연산만 두고 GEMM, log, mean은 호출 thread에서 slice별로 지금과 같은 모양(48x257, 48x40)으로 돌린다. (2) `mean(axis=1)`의 누적 순서와 fancy index 결과의 메모리 배치가 바뀌면 pairwise 합 여부가 달라지므로, 비트가 다르면 그 단계는 창별 호출로 남긴다. (3) block 임시 배열이 thread당 15-30 MB라 2분짜리 model-free run의 peak RAM +10 % 한도를 넘을 수 있어 B를 4-8로 묶고 peak를 잰다. test는 7999/8000/8001 길이 혼합, 0.1-0.5 s의 짧은 영역, tail 창, 무음에서 (windows, Z)가 `np.array_equal`인지와 `AUDIOANALIZER_CPU_THREADS` 1과 4의 동일성을 MSI와 노트북 양쪽 numpy에서 본다. 3초 clip은 block이 1개라 `run_blocks`가 inline으로 돌아 느려지지 않는다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 없을 것으로 예상(테스트 필요). 독립 추정: 기본 GPU run과 quick suite에서는 0이다(simple은 model-free와 fallback에서만 돈다). profile 60분 10.48 s 중 이 stage의 FFT는 36,792회 x 0.18 ms = 약 6.3-6.6 s이고 thread 4개로 약 1.8-2.2 s가 되어 약 4.3 s를 줄인다. 창당 호출 overhead는 self 3.0 s 중 실제 약 0.6-0.9 s와 `_dct_matrix` 0.33 s에서 약 0.8 s, thread 안의 원소별 연산에서 약 0.5-1 s를 줄여 합계 약 5.5-6 s(profiler 기준)이고, profiler 팽창을 빼면 60분당 약 4-5.5 s, 100분당 약 7-9 s로 추정한다. finding의 '3-4 s 수준이 된다'는 GEMM을 호출 thread에 남기면 약 4.5-5 s가 현실적이다. 원소별 연산과 순서가 유지되므로 E1은 타당하지만 세 곳은 test로만 증명된다: `mfcc(...).mean(axis=0)`는 (48,20) view의 순차 누적이라 block 배열의 메모리 배치가 달라져 nditer가 축을 바꾸면 pairwise 합이 되어 마지막 비트가 달라지고, FFT의 행 독립성은 numpy 1.26과 2.x 구현이 달라 양쪽에서 확인해야 하며, GEMM은 src 어디에도 BLAS thread 설정이 없어(Grep 확인) worker thread에서 동시에 부르면 분할과 성능이 달라질 수 있다. 따라서 GEMM, log, mean은 호출 thread에서 slice별 같은 모양으로 돌리고 thread에는 gather, FFT, 원소별 연산만 둔다. 메모리가 실제 제약이다: f0 쪽 임시 배열이 창당 약 1.5 MB, MFCC 쪽 약 0.7 MB라 B=16에 thread 4개면 약 140 MB이고, 2분 model-free run의 +10 % 한도(수십 MB)를 넘으므로 B는 2-4로 묶고 peak RAM을 재야 한다. 0.1-0.5 s의 짧은 영역과 드문 길이는 지금 함수로 두고, 창 수가 적으면 기존 경로를 써서 짧은 clip이 느려지지 않게 한다. test는 7999/8000/8001 혼합, tail 창, 무음(f0 NaN), 전부 무성인 경우에서 (windows, Z)의 `np.array_equal`과 `AUDIOANALIZER_CPU_THREADS` 1과 4의 동일성을 MSI와 노트북 numpy 모두에서 본다. 기존 최적화와의 충돌은 없다(`dsp.run_blocks` 선례와 같은 방식이다).

#### DIA-01 · pyannote community-1 추론을 in-house port로 옮겨 pyannote.audio import chain(7.8 s)을 프런트 임계 경로에서 없앤다
- **등급**: 영향 A · 정확성 E1 · 공수 XL · 우선순위 P1 · 분류 architecture · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/diarization.py:287-334,445-476; src/audioanalizer/pipeline/stages/diarization.py:133-143,262-277 (TF32); src/audioanalizer/pipeline/stages/diarization.py:176-178,439-442 (_pyannote_version); src/audioanalizer/pipeline/stages/diarization.py:200-222 (CPU 재시도); src/audioanalizer/_tmimport.py:1-102`
- **현재 동작**: `_load_pyannote_pipeline`이 `from pyannote.audio import Pipeline`(300-301)로 lightning, torchmetrics, pandas, matplotlib, sklearn, optuna, OpenTelemetry 등을 전부 import한다. 등록부 기준 chain은 thread에서 7.8 s이고, main은 diarization stage에서 약 3.8 s(7.59 − 3.8)를 import와 load 대기로 보낸다. 같은 GIL을 쓰는 language ID는 2.1 s에서 4.2-4.5 s로 늘어난다 [R4, R65]. `_tmimport`는 이 chain에서 transformers만 옮긴 것이다 [R3].
- **제안**: ecapa.py(SpeechBrain 없이 ECAPA를 돌리는 port)와 같은 방식으로 community-1 전용 port 모듈을 둔다: segmentation net(SincNet+LSTM+Linear, powerset), WeSpeaker ResNet34와 kaldi fbank, sliding 추론과 aggregate, speaker count, PLDA+VBx(numpy/scipy), reconstruct, 구간화. 가중치는 `scripts/download_models.py` 단계(또는 첫 실행)에 pyannote.audio로 한 번 읽어 state_dict와 하이퍼파라미터를 safetensors+json으로 캐시하고(원본 파일의 stat과 pyannote 버전을 key로), 이후 실행은 torch와 scipy만 import한다. checkpoint 모양이 기대와 다르거나 캐시가 없거나 `diarization.model`이 다르면 지금의 pyannote 경로를 그대로 쓴다. `fix_reproducibility`의 TF32 off도 같은 시점에 재현한다. pyannote.audio 4.0 소스를 이 세션에서 읽지 못했으므로 구성 요소 목록은 가정이다.
- **기대 효과**: 상한은 pyannote 전용 GIL 작업량이다. chain 7.8 s 중 torch 1.20, sympy 0.65, networkx 0.34, pandas 0.46은 torch._dynamo와 transformers 쪽으로 옮겨갈 뿐이고(R7, R8), 이름이 확인된 순수 제거분은 matplotlib 0.39 + sklearn 0.33 + lightning 0.30 + torchmetrics 0.30 + pyannote.database 0.44 = 약 1.8 s이며 나머지 약 3.8 s는 구성이 기록에 없다. R4에서 프런트 3 s 단축이 처리 시간 0.6-0.7 s로만 나타난 전례가 있어 항목당 1-3 s로 낮춰 보되 측정 전에는 미확정이다. (분석가 원추정: 프런트 14.26 s가 torch import + ingest + VAD + LID(단독 2.1 s) + 작은 load + run 3.8 s로 줄어 항목당 약 2-4 s로 추정한다. 6개 항목이 모두 프런트를 내므로 스위트 12-24 s(4-8 %)다. sympy와 torch._dynamo처럼 transformers도 쓰는 모듈은 `stt-imports` thread로 옮겨갈 뿐이므로 상한은 아니다. 측정 필요.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 같은 가중치에 같은 torch 연산을 같은 순서로 부르면 bit-identical이 기대된다. clustering은 numpy/scipy 코드를 그대로 옮긴다. MSI에서 segmentation, embedding, hard cluster, 최종 구간을 pyannote 경로와 `np.array_equal`로 비교해 증명해야 하며, 다르면 기각한다.
- **잃을 수 있는 것**: 유지보수: community-1 구조에 고정되고 pyannote 내부 로직(수백 줄)을 따라가야 한다. 라이선스: pyannote.audio와 asteroid-filterbanks는 MIT라 고지 후 port할 수 있고, 가중치(CC-BY-4.0)는 그대로다. 견고성: fallback 경로가 하나 더 생긴다. 가중치 캐시 디스크 약 33 MB.
- **검증 방법**: equivalence test: quick suite 6개와 AMI 긴 회의 1개에서 port와 pyannote 경로의 `diar_segments`가 완전히 같아야 한다(GPU와 CPU 모두). A/B: 전 항목의 fresh CLI wall과 프런트 timer(STT 시작 시각). 먼저 `-X importtime`으로 pyannote만 쓰는 모듈의 합을 재서 이득의 상한을 확인한다.
- **선행 기록**: R7, R8 (stand-in 모듈은 정확하지 않다는 이유로 미추진; port는 다른 접근), R3, R4, R9, R10, open lead 13 (검증: 기각 이력 있으나 새 각도)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 가능 · 판정 가드 조건부 유지. 저장소 쪽 사실은 맞지만 pyannote 4.0 내부 구성은 이 세션에서 확인 불가이고, '2-4 s'는 프런트 timer 기준이라 wall 이득으로 검증되지 않았다. 손실 시나리오: (1) pyannote의 fix_reproducibility가 프로세스 끝까지 TF32를 꺼 두는 것을 그대로 재현하지 않으면 뒤의 모든 GPU stage 출력이 바뀐다. (2) 모델 생성 시 layer 초기화가 torch 전역 난수를 쓰므로 load 뒤 난수 상태가 달라질 수 있어, Whisper temperature fallback 등 뒤 stage가 자체 seed를 다시 거는지 확인해야 한다. (3) `pipeline_info.diarization.version`이 `_pyannote_version()`(import pyannote.audio)에서 오므로 import 없이 같은 문자열을 내야 한다. (4) min/max_speakers 경로, GPU 실패 후 CPU 재시도, BACKEND_FALLBACK 문구, 변환을 첫 실행에 하면 cold run이 느려지는 점도 맞춰야 한다. 가장 강한 반론은 XL 규모의 이중 구현 유지비다. MSI에서 `-X importtime`으로 pyannote 전용 모듈 합을 먼저 재서 2 s 미만이면 접고, 진행 시 segmentation, embedding, cluster, 최종 구간을 GPU와 CPU 모두 `np.array_equal`로 증명하며 하나라도 다르면 기각한다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 가능. 독립 추정: 프런트 timer 기준 상한은 약 2.5-3 s다: 지금 14.26 s = T0 약 2.3 + chain 7.8 + 대기 0.38 + run 3.8이고, port 뒤에는 T0 + (VAD 0.8 + LID 2.1 + run의 CPU 부분 + pyannote chain에서 옮겨오는 torch 1.20, sympy 0.65, networkx 0.34를 더한 STT import 약 6.0 s가 GIL을 나눠 쓰는 약 9-9.5 s) = 약 11.3-11.8 s다. R4에서 프런트 3 s 단축이 처리 시간 0.6-0.7 s로만 나타났으므로 실현치는 항목당 약 1-3 s, 스위트 약 6-18 s(2-6 %)로 보며 측정 전에는 미확정이다. finding의 2-4 s 상단은 과대다. 가장 강한 반론은 이득이 pyannote 구속이 아니라 프런트의 GIL 총량에 묶여 있다는 점이다: R4 이후 fresh CLI에서 main의 pyannote 대기는 이미 0.38 s이고(R61: stage 3.98-4.11 s), 남은 손해는 LID의 경합 약 2.1 s인데, port 뒤에는 `FRONT_LOADS`가 일찍 풀려 transformers import(3.83 s + 옮겨오는 약 2.2 s)가 VAD, LID와 같은 GIL을 쓰게 되어 R10의 '겹치면 섞일 뿐'이 다시 적용된다. pyannote 4.0 내부(segmentation의 Inference와 aggregate, VBx와 PLDA, `Audio.crop`, pyannote.core의 구간화 산술, min/max_speakers 때의 sklearn KMeans 여부, `fix_reproducibility`가 TF32 외에 건드리는 것)는 .venv를 읽지 못해 확인 불가이며, MSI에서 소스와 `-X importtime`으로 확인해야 한다. 손실 시나리오: SincNet filter 생성, kaldi fbank, 구간 경계 산술 중 하나라도 연산 순서가 다르면 마지막 비트가 달라져 powerset argmax나 구간 경계가 뒤집히는 E3가 되므로, segmentation, embedding, cluster, 최종 구간이 GPU와 CPU 모두 `np.array_equal`이 아니면 기각이다. TF32 off와 `Diarization.ahead`의 문맥, `pipeline_info`의 버전 문자열, CPU 재시도와 BACKEND_FALLBACK 문구, min/max_speakers 경로를 그대로 재현해야 하고, 변환은 `download_models.py`에서만 해야 cold run이 느려지지 않는다. 전역 난수 소비 차이는 Whisper가 `manual_seed`를 다시 걸므로(stt_models.py:1138-1144) 저장소 코드에서는 문제가 없다. XL 규모의 이중 구현을 pyannote 버전마다 다시 증명해야 하는 유지비(규칙 8)가 1-3 s와 맞는지는 pyannote 전용 import 합의 실측(2 s 미만이면 접는다) 뒤에 판단한다.

#### DIA-06 · simple backend: 창마다 다시 만드는 상수(`_dct_matrix`, `np.hamming`, 프레임 index 격자, n_fft)를 lru_cache로 재사용한다
- **등급**: 영향 B · 정확성 E0 · 공수 XS · 우선순위 P1 · 분류 redundant-work · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/pipeline/stages/diarization.py:529-535,556-557,561,583,586 (mel_filterbank의 선례 506-526)`
- **현재 동작**: `mfcc`가 호출마다 `_dct_matrix(n_mfcc + 1, n_mels)`(561), `np.hamming(frame)`(557), index 격자 `idx`(556)를 새로 만든다. `estimate_f0_hz`도 `idx`(583)와 `n_fft`(586)를 새로 계산한다. profile 60분: `_dct_matrix` 12,264회에 0.328 s다. `mel_filterbank`만 `lru_cache`가 걸려 있다(506).
- **제안**: `_dct_matrix`에 `@lru_cache(maxsize=8)`를 걸고 `setflags(write=False)`로 읽기 전용으로 돌려준다(`mel_filterbank`와 같은 방식). `_hamming(frame)`과 `_frame_index(frame, hop, n_frames)`도 같은 방식의 작은 캐시로 둔다. `x`의 float64 변환은 `_window_features`에서 한 번 하고 두 함수에 넘긴다(두 함수의 `np.asarray(..., float64)`는 그대로 no-op이 된다).
- **기대 효과**: `_dct_matrix` 12,264회 0.328 s(노트북 profile 60분)에 hamming, index 격자 2개, n_fft 계산 약 30-35 µs x 12,264 = 약 0.4 s를 더해 60분당 0.5-0.7 s(profiler 포함), profiler를 빼면 0.3-0.5 s로 추정한다. simple backend가 도는 model-free와 fallback run에만 해당하고 기본 GPU 경로(pyannote)에서는 0이다. (분석가 원추정: 60분에서 `_dct_matrix` 0.33 s에 나머지 0.2-0.4 s(추정)를 더해 약 0.5-0.7 s, 오디오 1분당 약 10 ms다(profiler 수치, 참고용). DIA-05를 하면 대부분 흡수된다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 같은 인자로 같은 식이 내는 같은 배열을 재사용할 뿐이다. 이 배열들은 `mel @ dct.T`, 곱셈, fancy index의 읽기 입력으로만 쓰인다.
- **잃을 수 있는 것**: 없음에 가깝다. 캐시된 배열을 호출자가 수정하면 안 되므로 읽기 전용 flag로 막는다. `_dct_matrix`를 직접 부르는 외부 코드는 src, tests, bench, scripts에서 `mfcc`뿐이다.
- **검증 방법**: test: 캐시 전후 `mfcc`와 `estimate_f0_hz` 출력이 `np.array_equal`이어야 하고 돌려받은 배열에 쓰면 ValueError가 나야 한다. model-free 60분 diarization timer.
- **선행 기록**: 없음 (laptop profile이 `_dct_matrix` 재생성을 지적) (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 구성상 없음 · 판정 유지. 인용한 코드와 profile 수치가 모두 맞고, `_dct_matrix`, `mfcc`, `estimate_f0_hz`를 부르는 곳은 src, tests, bench, scripts에서 diarization.py 안뿐임을 Grep으로 확인했다. 같은 인자가 내는 같은 배열의 재사용이라 E0이다. 짧은 영역은 창 길이가 제각각이라 `_frame_index`의 key(n_frames)가 여러 개 생기므로 maxsize를 32-64로 잡고 읽기 전용 flag를 건다. 같은 area의 LXS-09(DCT와 Hamming만)는 이 항목의 부분집합이다. DIA-05를 채택하면 이득의 대부분이 거기에 흡수된다. test는 캐시 전후 `np.array_equal`과 쓰기 시 ValueError로 충분하다.

#### DIA-02 · pyannote load 중 lightning `load_from_checkpoint`의 `inspect.stack()` 2회(0.58 s, realpath 0.38 s 의심)를 context 0 호출로 바꾼다
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 model-lifecycle · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/diarization.py:300-305 (대상 코드는 저장소 밖 lightning.pytorch.utilities.model_helpers: 확인 불가)`
- **현재 동작**: `Pipeline.from_pretrained`(304-305)는 segmentation과 embedding 모델을 각각 lightning의 `load_from_checkpoint`로 읽는다. 등록부 R29: 'two inspect.stack calls from lightning's load_from_checkpoint 0.58, realpath 0.38'이 명명만 되고 잘리지 않았다. 가정(lightning 소스 기억): `lightning.pytorch.utilities.model_helpers`의 restricted classmethod wrapper가 TorchScript 여부를 보려고 `inspect.stack()`의 `frameinfo.filename`만 읽는다. 기본 context=1은 스택의 모든 프레임에 대해 linecache로 소스 파일을 읽고, `inspect.getmodule`이 sys.modules 전체(3,000개 이상)에 `os.path.realpath`를 건다.
- **제안**: `_load_pyannote_pipeline`에서 `Pipeline.from_pretrained` 호출 동안만 context manager로 `lightning.pytorch.utilities.model_helpers` 모듈의 전역 이름 `inspect`를 proxy로 바꾼다. proxy는 `stack()`만 실제 `inspect.stack(0)`으로 보내고 나머지 속성은 실제 모듈에 위임하며, finally에서 원복한다. 해당 모듈과 wrapper가 기대한 모양일 때만 설치하고 `AUDIOANALIZER_...=0` 스위치를 둔다. 표준 라이브러리 `inspect` 자체는 건드리지 않는다.
- **기대 효과**: R29의 분해(1.16 + 1.17 + 0.58 = 2.91 s)가 이미 합계 2.78 s를 넘으므로 realpath 0.38 s는 inspect.stack 0.58 s 안의 값이고, 상한은 0.9 s가 아니라 0.58 s(profiler 포함, new3/new4 시기)다. 지금은 _tmimport로 load 시점의 sys.modules가 줄었고 Windows realpath의 system call 구간은 GIL을 놓을 수 있어 프런트 실이득은 0.1-0.4 s로 추정한다. (분석가 원추정: R29 수치(profiler, new3/new4 시기)로 inspect.stack 0.58 s이고, realpath 0.38 s가 그 안의 것이면 합쳐 최대 약 0.9 s다. 실제 wall은 0.3-0.6 s로 추정한다. load thread가 프런트 임계 경로이므로 6개 항목 모두에 적용된다. 측정 필요.; 근거 유형: 로그에서 유도)
- **무손실 근거**: `FrameInfo.filename`은 context 값과 무관하게 `getsourcefile(frame) or getfile(frame)`으로 정해지므로 wrapper의 is_scripting 판정이 같다. 읽는 가중치와 만드는 모델은 그대로다.
- **잃을 수 있는 것**: lightning 버전에 따라 wrapper 구현이 다를 수 있어 모양 검사가 필요하다. linecache와 `inspect.getmodule`의 캐시가 여기서 데워지지 않으므로, 뒤에서 처음 `inspect.getmodule`을 부르는 코드(transformers 등)로 비용이 옮겨갈 수 있다. 총합을 측정해야 한다.
- **검증 방법**: MSI에서 cProfile callers로 `inspect.stack`과 `realpath`의 호출자를 확인한다. test: proxy 설치 전후 `load_from_checkpoint`가 같은 state_dict hash를 주고 설치 후 전역이 원복되는지 본다. A/B: pyannote load thread timer와 STT 시작 시각.
- **선행 기록**: R29 (OPEN), open lead 12 (검증: 일부 선행)
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. lightning 소스는 이 세션에서 읽을 수 없어 wrapper 모양은 확인 불가지만, CPython 3.11-3.13의 `getframeinfo`는 context와 무관하게 `getsourcefile(frame) or getfile(frame)`로 filename을 정하므로 판정이 같다는 논거는 성립한다. proxy가 스택에 프레임 하나를 더하지만 그 경로에 torch/jit가 없어 결과는 같다. 손실 가능성은 출력이 아니라 속도다: linecache와 `inspect.getmodule`의 module 색인이 여기서 데워지지 않아 뒤에서 처음 부르는 코드로 비용이 옮겨갈 수 있으므로 load thread timer가 아니라 run 전체 wall과 STT 시작 시각으로 판정해야 한다. guard: 모듈의 `inspect`가 표준 모듈이고 `_restricted_classmethod_impl`이 있을 때만 설치, finally 원복(예외 경로 포함), 환경 변수 스위치, prefetch 없이 main thread에서 load하는 경로도 같은 동작. test는 설치 전후 state_dict hash 동일과 전역 원복을 본다.

#### DIA-07 · pyannote reconstruct(회의 0.13 s, T에 선형)의 프레임별 Python loop와 버려지는 exclusive diarization을 확인하고 vectorized 대체물을 설치한다
- **등급**: 영향 B · 정확성 E1 · 공수 S · 우선순위 P1 · 분류 vectorization · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/diarization.py:463-466; src/audioanalizer/pipeline/stages/diarization.py:337-351 (설치 선례)`
- **현재 동작**: `_run_pyannote`는 `result.speaker_diarization`만 쓰고(466) 4.x가 함께 만드는 `exclusive_speaker_diarization`은 버린다(464-465의 주석). 등록부 R61: reconstruct 0.13 s(285 chunk). 가정(pyannote 4.0 소스 기억, 이 세션에서 읽지 못함): `to_diarization`이 프레임마다 `for i in range(c.item()): binary[t, speakers[i]] = 1.0`을 도는 Python loop이고, exclusive 출력을 위해 reconstruct를 한 번 더 한다.
- **제안**: 먼저 MSI에서 reconstruct를 line profile해 loop의 몫을 확인한다. 맞다면 `_install_embeddings_per_chunk`와 같은 방식(기대한 모양일 때만 설치, 아니면 그대로)으로 `to_diarization`의 선택 loop를 `rank = argsort(-act, axis=-1)`에 `put_along_axis(binary, rank, arange(K)[None] < count[:, None], axis=-1)`로 바꾼 함수를 설치한다. exclusive 출력의 생략은 `apply` 전체를 바꿔야 하므로 제안하지 않는다.
- **기대 효과**: 상한은 reconstruct 0.13 s(회의)다. 프레임 약 17,600개에 프레임당 2-3 µs로 보면 loop가 호출당 0.04-0.06 s이고 exclusive용으로 두 번 돌면 0.08-0.12 s라 대부분일 수 있으나 추정이다. T에 선형이라 100분에 최대 약 2 s다. (분석가 원추정: 회의에서 최대 0.13 s 중 loop의 몫(미측정)이다. T에 선형이라 100분에서는 약 2.6 s 중 그만큼이다. 측정 필요.; 근거 유형: 측정 필요)
- **무손실 근거**: 프레임마다 활성도 상위 count개 화자에 1.0을 쓰는 같은 대입을 배열 연산으로 할 뿐이며 부동소수점 연산이 없다. argsort의 동률 처리도 같은 호출을 쓰면 같다. pyannote 원 함수와 `np.array_equal`로 증명한다.
- **잃을 수 있는 것**: pyannote 내부 구조에 대한 가정이 틀리면 발견 자체가 무효다. 내부 함수를 하나 더 대체하므로 버전이 바뀔 때 깨질 수 있어 모양 검사와 원 함수 fallback이 필요하다.
- **검증 방법**: MSI에서 pyannote 4.0.x 소스와 line profile을 확인한다. test: 무작위 activation과 count(0, 1, 2, 화자 수 초과 포함)에서 원 함수와 대체 함수의 출력이 같아야 한다. quick suite와 14분 회의의 `diar_segments`가 동일해야 한다.
- **선행 기록**: R61 (reconstruct 0.13 s, OPEN), R57 (내부 함수 대체의 선례) (검증: 일부 선행)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 저장소 쪽 사실(466행은 `speaker_diarization`만 쓴다)은 맞지만 `to_diarization`의 프레임별 loop와 reconstruct 2회는 pyannote 소스 미확인 가정이고, 0.13 s 중 loop의 몫은 측정된 적이 없다. 대체 함수는 같은 argsort 결과에 대입만 하고 부동소수점 연산이 없어 비트 동일을 증명할 수 있다. 다만 aggregate, pad, crop까지 함수 전체를 옮겨야 하므로 검증한 pyannote 버전과 원 함수 소스 hash가 맞을 때만 설치하고 아니면 원 함수를 쓴다. 원 함수는 count가 화자 수를 넘으면 IndexError이고 배열 연산은 조용히 지나가므로 그 경우의 동작도 맞춘다. test는 무작위 activation(동률, NaN 포함)과 count(0, 1, 2)에서 원 함수와 `np.array_equal`이어야 한다. 먼저 MSI에서 line profile로 loop 몫을 재고 0.05 s 미만이면 접는다.

#### DIA-12 · simple backend: smoothing과 구간 병합의 영역별 `np.where`(O(R·n))와 위치별 `np.unique`를 경계 배열과 배열 비교로 바꾼다
- **등급**: 영향 B · 정확성 E1 · 공수 S · 우선순위 P1 · 분류 algorithmic-complexity · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/pipeline/stages/diarization.py:729-739,793-813`
- **현재 동작**: smoothing(796-798)과 병합(803-804)이 영역마다 `np.where(region_ids == ri)`로 n개 전부를 비교한다. 두 번에 걸쳐 O(R·n)이고 R과 n이 모두 T에 비례하므로 형식상 T^2이다. `_mode_filter_labels`는 위치마다 `np.unique(..., return_counts=True)`를 부른다(736; profile 60분에 570회 호출, 0.257 s). 병합은 numpy scalar를 하나씩 꺼내는 Python loop다(807-812).
- **제안**: `region_ids`는 창을 영역 순서로 붙이므로(620-627) 비감소다. 경계는 `np.flatnonzero(np.diff(region_ids)) + 1`로 얻어 slice로 돈다. width 3의 mode filter는 `out[1:-1] = np.where(l[:-2] == l[2:], l[:-2], l[1:-1])`와 같다(세 값 중 2개 이상 같은 값이 있으면 그 값, 없으면 유지). 이를 전체 배열에 한 번 적용하되 앞뒤 창이 같은 영역인 위치에만 쓴다. 병합은 같은 영역 안에서 `smoothed[1:] != smoothed[:-1]`인 위치를 찾아 `np.minimum(ws[j] + half_overlap, we[j-1])`로 경계를 낸다. width가 3이 아니면 지금 함수를 쓴다.
- **기대 효과**: `_mode_filter_labels` 0.257 s(profile 60분, `np.unique` 약 1.1만 회)가 거의 사라지고 `np.where` 570 x 2회 x 약 15 µs = 약 17 ms와 병합 loop 수 ms가 더해져 60분당 약 0.2-0.3 s다. 영역이 수천 개인 100분 실제 음성에서는 O(R·n) 항이 0.1-0.2 s 더 준다. model-free와 fallback 한정이다. (분석가 원추정: 60분에서 mode filter 0.257 s가 거의 사라지고, O(R·n) 항(R 570 x n 12,264 x 2회, 수 ms)이 O(n)이 된다. 100분의 실제 음성(R 수천)에서 약 0.1 s가 더 준다. 오디오 1분당 약 5 ms다(profiler 수치, 참고용).; 근거 유형: 로그에서 유도)
- **무손실 근거**: label 비교는 정수 연산이라 정확하다: a == c이면 a, 아니면 b라는 규칙이 `counts.max() * 2 > 3` 분기와 모든 경우(전부 같음, 두 개 같음, 전부 다름)에서 일치한다. 경계값은 같은 float64 덧셈과 min이다.
- **잃을 수 있는 것**: 없음에 가깝다. `_mode_filter_labels`의 일반 width 구현은 남겨 둔다. 영역 길이가 3 미만일 때 원본을 그대로 돌려주는 규칙(731-732)을 mask로 재현해야 한다.
- **검증 방법**: test: 무작위 label과 영역 길이(1, 2, 3, 긴 것)에서 새 smoothing과 병합이 지금 구현과 같은 `smoothed` 및 같은 구간 리스트(`==`)를 내야 한다. tests/test_diarization_simple.py 전체가 통과해야 한다.
- **선행 기록**: 없음 (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 유지. 사실 관계는 맞다. 다만 profile의 570회는 `np.unique`가 아니라 `_mode_filter_labels`의 호출 수(영역 수)다. width 3에서 `a == c이면 a, 아니면 b`가 `counts.max() * 2 > 3` 분기와 모든 경우에 같고, filter가 `out`이 아니라 원래 `labels`를 읽으므로 전체 배열에 한 번 적용해도 같으며, 길이 1-2 영역은 '앞뒤 창이 같은 영역' mask로 저절로 유지됨을 코드로 확인했다. 병합은 `run_label`이 항상 직전 창의 label이라 `smoothed[j] != smoothed[j-1]`과 같고, 경계는 같은 float64 덧셈과 min이다. 구현할 때 지킬 것은 label 문자열(`f"c{int(label)}"`), 경계의 Python float 변환, 영역 순서대로의 구간 순서다. test는 무작위 label과 영역 길이 1/2/3/긴 것, 창이 모두 건너뛰어진 영역이 섞인 `region_ids`에서 `smoothed`와 구간 리스트의 `==`를 본다.

#### DIA-13 · simple backend: f0 자기상관의 n_fft 2048을 1024로 줄이면 FFT가 절반이지만 E2다 (결정이 뒤집힐 수 있어 증명 없이는 불채택)
- **등급**: 영향 B · 정확성 E2 · 공수 XS · 우선순위 P2 · 분류 numerics · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/diarization.py:576-599`
- **현재 동작**: `n_fft = 1 << ceil(log2(2 * frame))`(586)이라 16 kHz에서 프레임 640에 n_fft 2048을 쓰고, 창마다 24행의 rfft와 irfft를 한다(587-588). 실제로 쓰는 lag는 0과 32..266뿐이다(589, 593). 원형 자기상관이 선형과 같으려면 n_fft >= frame + lag_max = 906이면 충분하다. profile 60분: `_raw_fft` 6.78 s 중 diarization이 36,792회 호출이고 f0의 두 변환이 점 수로 약 80 %다.
- **제안**: n_fft를 `frame + lag_max` 이상의 2의 거듭제곱(16 kHz에서 1024)으로 줄인다. lag 0..266의 값은 수학적으로 같다. 다만 FFT 크기가 달라 반올림이 달라지므로, 채택하려면 argmax(594), voicing 문턱(596), energy 문턱(592)에서 뒤집힘이 없음을 증명하거나 A/B 규칙을 통과해야 한다.
- **기대 효과**: f0의 FFT는 12,264 x 2회로 약 5.2 s(`_raw_fft` 6.78 s x 36,792/38,200 x 점 수 비중 80 %)이고 절반이 약 2.6 s다. 아래 guard(top-2 partition 약 30-40 µs/창)를 빼면 60분당 약 2.2 s(profiler 수치, 오디오 1분당 약 35 ms), model-free와 fallback 한정이며 DIA-05의 thread와 함께 쓰면 wall 이득은 약 0.6 s로 준다. (분석가 원추정: f0 FFT 약 5.2 s의 절반인 약 2.6 s(60분, profiler 수치, 참고용), 오디오 1분당 약 40 ms다. 측정 필요.; 근거 유형: 정적 추정)
- **무손실 근거**: bit-identical이 아니다. 자기상관 값이 1e-13 수준에서 달라진다. `np.argmax`(594)는 두 lag가 거의 같은 값일 때, `peak_val > 0.3`과 `r0 > max * 1e-3`은 경계 근처에서 뒤집힐 수 있고, 그러면 log-f0 특징, clustering label, 구간이 달라질 수 있다. 구조적으로 배제할 방법이 없다.
- **잃을 수 있는 것**: 규칙 (1) 위반 가능성이 있다: 화자 label과 구간 경계가 바뀔 수 있다. model-free 출력에 의존하는 test의 기대값이 흔들릴 수 있다. 정확성 요구를 그대로 두면 채택하지 않는 것이 맞다.
- **검증 방법**: 채택을 검토한다면: 합성 음성과 실제 음성 여러 시간 분량에서 창별 `peak_lag`, voiced mask, 최종 구간이 모두 같은지 전수 비교하고, 한 건이라도 다르면 기각한다.
- **선행 기록**: 없음 (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 타당 · 손실 가능 · 판정 가드 조건부 유지. 수식은 맞다: frame 640, lag 32..266, n_fft 2048이고, 원형 자기상관은 lag <= n_fft - frame = 384까지 선형과 같아 1024로 충분하며 새 n_fft는 항상 지금 이하다. 틀린 점은 '구조적으로 배제할 방법이 없다'는 주장이다: 함수의 출력은 정수 `peak_lag`와 boolean `voiced`로만 정해지므로(`median(sr / peak_lag[voiced])`), voiced 후보 frame에서 1위와 2위 lag의 차, `peak_val - 0.3`, `r0 - max(r0) * 1e-3`이 여유(예: 상대 1e-9, FFT 반올림 약 1e-15의 6자리 위) 안에 들면 그 창만 지금의 2048 경로로 다시 계산하면 출력이 비트까지 같아진다. guard 없이 쓰면 argmax와 문턱이 뒤집혀 화자 label과 경계가 달라질 수 있으므로 원안 그대로는 불가다. test는 합성 음성, 실제 음성, 무음, 상수, 아주 작은 진폭 입력에서 창별 f0가 `==`인지와 fallback 발동 횟수를 본다. 가장 강한 반론은 이득이 model-free와 fallback에만 있다는 점이다.

#### LGP-09 · pyannote embedding: 다음 batch의 H2D(pinned, non_blocking)와 fbank를 현재 batch의 `.cpu()` 전에 queue한다
- **등급**: 영향 B · 정확성 E1 · 공수 M · 우선순위 P2 · 분류 gpu-inference · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/diarization.py:388-397,402-417; src/audioanalizer/pipeline/stages/diarization.py:337-351 (설치 검사)`
- **현재 동작**: `run()`은 batch마다 `w.to(device)`(pageable 동기 복사), `model(...)`(fbank + ResNet), `e.cpu()`(동기)를 차례로 한다. 다음 batch의 crop, `np.stack`, H2D, fbank launch는 그 뒤에 시작한다. registry 3.7은 ResNet 173 ms x 18 batch, fbank 22회 0.36-0.39 s(host 쪽), crops 0.04 s다.
- **제안**: loop를 한 batch 앞서게 한다. batch k의 ResNet을 queue한 직후 `e_k.cpu()` 전에 batch k+1의 crop과 stack을 한다. 재사용 pinned buffer(size x 1 x samples float32 약 10 MB, 2개 교대)에 써서 `.to(device, non_blocking=True)`로 보내고 `model.compute_fbank(w)`까지 queue한 뒤 `e_k`를 읽는다. ResNet은 `model.resnet(fbank, weights=m)[1]`로 부른다. 이 분해가 pyannote 4.0의 WeSpeaker forward와 같은지 소스로 확인하고 `_install_embeddings_per_chunk`의 검사에 `compute_fbank`를 추가한다. pageable 복사는 stream의 앞선 kernel을 기다리므로 pinned + non_blocking이 필수다.
- **기대 효과**: fbank 0.36-0.39 s는 22회 값이고 loop 안은 18회이며 첫 batch는 겹칠 수 없으므로 상한은 약 0.38 x 18/22 x 17/18 + crops 0.04 = 약 0.33 s다. fbank timer 중 GPU 대기분은 겹쳐도 줄지 않으므로 quick meeting 0.1-0.3 s, 오디오 1분당 0.02-0.06 s로 본다. (분석가 원추정: 최대 fbank host 시간 0.36-0.39 s + crop 0.04 s = quick meeting 약 0.4 s(diarization 실행 3.8 s의 10 %)다. 오디오 1분당 약 0.08 s, 100분이면 약 8 s다. fbank 구간에 GPU가 실제로 노는지는 측정 필요다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 각 batch는 같은 입력, 같은 shape(size 고정, 마지막 batch padding 유지), 같은 kernel을 받는다. batch 사이 queue 순서만 바뀐다.
- **잃을 수 있는 것**: device에 batch 하나 분량(waveform 10 MB + fbank 중간값 수십 MB)이 더 머문다. diarization 구간은 reserved 약 2.1 GB라 run 피크와 무관하다. pyannote 버전이 바뀌어 forward 분해가 맞지 않으면 현행 경로로 돌아가야 한다. pinned RAM이 20 MB 든다.
- **검증 방법**: 실제 모델로 `_embeddings_per_chunk` 결과를 `np.array_equal`로 비교한다(tests/test_speed_equivalence.py 스타일, CUDA 필요). opt-diar-parts 타이머 3회와 회의 DER 동일을 확인한다.
- **선행 기록**: R62 (fbank 0.36-0.39 s 측정), registry 6절 12번 (미시도), R57, R58 (검증: 일부 선행)
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 저장소 코드 서술은 맞다. 등록부 수치의 합(segmentation 0.48 + ResNet 3.12 + fbank 0.38 + 기타 0.2 > 3.78)으로 보아 fbank는 batch당 173 ms 안에 들어 있고, `forward = resnet(compute_fbank(w), weights)[1]` 분해는 pyannote 소스 확인 전까지 가정이다. guard: CUDA일 때만 쓰고 CPU와 GPU 실패 후 CPU 재시도 경로는 현행 loop, `compute_fbank`와 `resnet`이 있을 때만 설치, pinned buffer는 해당 batch의 read-back(sync) 뒤에만 다시 쓴다(어기면 조용한 입력 오염으로 E3가 된다). device에 한 batch 분량이 더 머물러 reserved pool이 커진 채 STT로 넘어갈 수 있으므로 peak CUDA(여유 90-171 MB)를 반드시 잰다. 기존 fake test의 Model에는 `compute_fbank`와 `resnet`이 없어 새 경로를 지키지 못하므로 새 fake와 MSI 실모델 `np.array_equal` test가 필요하다. 다른 loop의 같은 형태(R64, R88, R106)는 1 % 이내였으므로 먼저 fbank timer의 host 몫과 GPU 몫을 나눠 잰다. DIA-10을 포함한다.
- **동일 제안(병합됨)**: DIA-10

### 6.5.4 채택 후보 (영향 C: 미세 최적화 · 코드 건강)

#### DIA-11 · simple backend: 50 % 겹치는 인접 창의 MFCC 프레임(창당 48개 중 22개)을 재사용한다
- **등급**: 영향 C · 정확성 E2 · 공수 M · 우선순위 P3 · 분류 redundant-work · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/diarization.py:549-562,602-627`
- **내용**: 창은 0.5 s, hop은 0.25 s(45-46)라 인접 창이 4000 표본 겹치고, `mfcc`의 프레임 hop은 160 표본이다. 표본 시작 차가 정확히 4000이면 창 j+1의 프레임 1..22는 창 j의 프레임 26..47과 같은 표본이다(프레임 0은 pre-emphasis의 첫 표본 처리(550) 때문에 다르다). 그런데 창마다 48 프레임 전부의 FFT, mel, log, DCT를 다시 한다. f0 프레임(hop 320)은 4000/320 = 12.5라 겹치는 창 사이에 맞지 않아 공유할 수 없다. → 영역 안에서 창 j의 프레임별 MFCC 행(48 x 20)을 한 창 동안 보관한다. 다음 창의 표본 시작 차가 정확히 4000이면 프레임 1..22는 보관한 행을 복사하고 프레임 0과 23..47만 계산한 뒤, 48행을 같은 순서로 쌓아 `.mean(axis=0)`을 낸다. 차가 3999나 4001이면(float 절단) 전부 계산한다.
- **효과와 무손실 근거**: mfcc 3.29 s 중 frame 수에 비례하는 부분은 rfft, abs, hamming 곱, fancy index의 약 1.3-1.4 s뿐이고(self 1.59의 대부분과 dct 0.33은 그대로), 46 %인 약 0.6 s에서 창당 보관, 복사, 검사 약 0.15 s를 빼면 60분당 0.4-0.5 s다. DIA-05의 thread 뒤에는 0.15 s 미만이라 제시한 1.0-1.3 s는 약 2배 과대다. (정적 추정) / 재사용하는 행은 같은 표본에 같은 연산을 한 결과다. 다만 `spec @ fb.T`가 48행 GEMM에서 26행 GEMM으로 바뀌고 행 위치도 달라진다. BLAS kernel이 행 위치와 무관하게 같은 비트를 낸다는 것은 test로 증명해야 하며, CPU별 kernel(Haswell, SkylakeX, Zen)마다 다를 수 있다.
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 가능 · 판정 가드 조건부 유지. frame 대응은 맞다: 4000/160 = 25라 창 j+1의 frame 1..22가 창 j의 26..47과 같은 표본이고, frame 0은 pre-emphasis 첫 표본(550) 때문에 다르며, f0는 12.5라 공유할 수 없다. 그러나 제안대로 MFCC 행을 재사용하면 `spec @ fb.T`가 48행에서 26행 GEMM으로 바뀐다. R57이 'a different GEMM row count'로 embedding의 33-66 %만 비트가 같았다고 기록했으므로 E1이 아니라 E2 위험이고, 첫 창 쌍의 런타임 자기 검사는 확률적 증거일 뿐이다. 손실 없는 형태는 power spectrum 행(rfft와 abs**2, 행별로 독립)까지만 재사용하고 48행 GEMM, log, DCT, mean은 지금 모양 그대로 돌리는 것이며, 이 변형만 채택할 수 있다. R58의 'chunk마다 자기 평균으로 centering'은 pyannote embedding 이야기라 여기에는 해당하지 않는다. DIA-05와 구현이 충돌하고 그 뒤 실익이 거의 없으므로 DIA-05가 채택되면 계획에서 빼는 것이 맞다.

#### DIA-14 · `_embeddings_per_chunk`의 chunk별 mask 준비(nan_to_num 2회, 화자별 np.sum loop)를 batch 단위 배열 연산으로 바꾼다
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 vectorization · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/diarization.py:402-407`
- **내용**: chunk마다 `np.nan_to_num(...).astype(np.float32)`를 두 번 하고(404-405) 화자별 list comprehension에서 `np.sum(cm)`을 3번 부른 뒤 `np.stack`을 한다(406-407). `exclude_overlap`이 False면 `clean_data is data`(380)라 같은 변환을 두 번 하고 항상 cm을 고른다. 회의에서 285 chunk x 작은 numpy 호출 약 8개다. → batch(`size`개 chunk) 단위로 `data[i:i+size]`와 `clean_data[i:i+size]`를 한 번에 `nan_to_num`과 `astype(np.float32)` 처리한다. `use = clean.sum(axis=1) > min_num_frames`(모양 (size, speakers))로 `np.where(use[:, None, :], clean, masks).transpose(0, 2, 1)`을 만들어 (size, speakers, frames) weights로 쓴다. `exclude_overlap`이 False면 clean 쪽 변환을 생략한다. 전체 배열이 아니라 batch 단위로 해서 메모리는 지금과 같게 둔다.
- **효과와 무손실 근거**: 회의에서 약 10-20 ms(285 x 약 40-70 us 추정), 오디오 1분당 2-4 ms다. DIA-10과 함께 CPU 준비 구간을 줄인다. (정적 추정) / mask는 0과 1(NaN은 0으로 바뀜)이라 프레임 합이 float32에서 정확한 정수이고 합산 순서와 무관하다. 선택되는 행과 값이 같다. mask가 0/1이 아닌 입력에서도 같은지는 test로 본다.

#### DIA-18 · `_run_pyannote`의 `segments.sort`와 `DiarSegment` 이중 생성은 `relabel_by_first_appearance`가 다시 하므로 중복이다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/diarization.py:468-472; src/audioanalizer/pipeline/stages/diarization.py:482-492; src/audioanalizer/pipeline/stages/diarization.py:193`
- **내용**: `_run_pyannote`가 D개의 `DiarSegment`를 만들고 `(start_sec, end_sec)`로 정렬한다(468-472). 곧바로 `relabel_by_first_appearance`가 같은 key로 `sorted`를 다시 하고(484) D개를 새로 만든다(489-492). 정렬 2회(O(D log D))와 객체 2D개다. D는 회의 5분에서 146, 100분에서 수천이다. → 472의 `segments.sort(...)`를 지운다(relabel의 안정 정렬이 같은 key로 같은 순서를 낸다). 원한다면 `_run_pyannote`가 (start, end, label) tuple을 돌려주고 relabel만 `DiarSegment`를 만들게 한다. 다만 `_run_pyannote`의 반환 형식을 fake로 대신하는 test가 있으므로 정렬 삭제만으로도 충분하다.
- **효과와 무손실 근거**: 수십 us에서 100분 파일의 약 1 ms 수준이다. 코드 정리에 가깝다. (정적 추정) / Python의 정렬은 안정적이라 같은 key로 정렬된 리스트를 다시 정렬하면 순서가 같고, 정렬하지 않은 리스트를 한 번만 정렬해도 두 번 한 것과 결과가 같다.

#### LXS-09 · simple 화자분리의 mfcc가 창마다 DCT 행렬과 Hamming 창을 다시 만든다 (mel_filterbank만 캐시됨)
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 caching · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/diarization.py:529-535; src/audioanalizer/pipeline/stages/diarization.py:557-561; src/audioanalizer/pipeline/stages/diarization.py:620-626`
- **내용**: `_window_features`가 창마다 `mfcc(x, sr)`를 부르고, `mfcc`는 매번 `_dct_matrix(n_mfcc + 1, n_mels)`(cos 행렬)와 `np.hamming(frame)`을 새로 만든다. `mel_filterbank`는 506행에서 `lru_cache`로 이미 캐시된다. 60분 프로파일: `_dct_matrix` 12,264회 0.328 s (model-free 전용 경로). → `_dct_matrix`에 `@lru_cache(maxsize=8)`를 붙이고 반환 배열을 `setflags(write=False)`로 만든다(`mel_filterbank`와 같은 방식). `np.hamming(frame)`도 frame 길이를 키로 하는 캐시 함수로 뺀다. `mel @ dct.T`와 `x[idx] * win[None, :]` 식은 그대로 둔다.
- **효과와 무손실 근거**: model-free 60분에서 약 0.33 s(프로파일 실측 누적), 즉 오디오 1분당 약 5.5 ms다. pyannote 백엔드에서는 0이다. (로그 실측) / 같은 인자로 같은 함수가 만든 배열을 재사용할 뿐이고, 이후 연산과 순서는 그대로다.

#### DIA-15 · pyannote pipeline 가중치(약 33 MB 추정)가 run 뒤에도 STT 내내 GPU에 남는다: 단일 파일 실행에서는 run 직후 내려 VRAM 여유를 준다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 memory-vram · 분석가 신뢰도 low · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/diarization.py:170-178; src/audioanalizer/pipeline/stages/diarization.py:256-258; src/audioanalizer/pipeline/stages/__init__.py:24`
- **내용**: `self._pyannote_pipeline`이 GPU에 올린 채 stage 인스턴스에 캐시되고(256-258), 인스턴스는 모듈 수준 리스트의 객체라(stages/__init__.py:24, runner.py:253) 프로세스가 끝날 때까지 산다. diarization 뒤에는 이 run에서 다시 쓰이지 않는데 segmentation과 ResNet34의 fp32 가중치가 STT의 peak CUDA(4,614-4,836 MB) 동안 함께 잡혀 있다. 등록부: 세 항목의 CUDA 여유가 90-171 MB다 [R107]. → `_run_pyannote_or_retry`가 성공한 뒤 `pipeline.to(torch.device('cpu'))`로 내리고 `_pyannote_device`를 갱신한다. 다음 run의 `_load_pyannote`가 캐시된 pipeline을 돌려줄 때 `ctx.device`로 다시 올린다(가중치 복사는 정확하다). 왕복 비용이 규칙 (3)에 걸리면 설정 flag나 CLI 단일 파일 경로에서만 켠다.
- **효과와 무손실 근거**: STT 동안 CUDA 약 33 MB(ResNet34 약 6.6 M과 segmentation 약 1.5 M 파라미터의 fp32, 추정)에 cuDNN 작업 버퍼가 있다면 그만큼이다. 비용은 `.to()` 왕복 수십 ms다. 측정 필요. (정적 추정) / 이 run에서 pyannote는 다시 쓰이지 않는다. 가중치의 CPU-GPU 이동은 비트 그대로의 복사라 다음 run의 결과도 같다.

#### DIA-16 · GPU 실패 후 CPU로 내린 pyannote pipeline이 같은 프로세스의 이후 모든 파일에서 CPU에 머문다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 model-lifecycle · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/diarization.py:208-220; src/audioanalizer/pipeline/stages/diarization.py:235-237`
- **내용**: `_run_pyannote_or_retry`가 GPU에서 실패하면 `pipeline.to(cpu)`와 `self._pyannote_device = 'cpu'`를 한다(212-213). `_load_pyannote`는 key `(cfg.model, ctx.device)`만 보고 캐시된 pipeline을 그대로 돌려준다(235-237). stage 인스턴스는 프로세스 수명이라, 한 파일의 일시적 OOM 뒤에 같은 프로세스가 처리하는 다음 파일들은 전부 CPU에서 diarization을 돌린다(ResNet fp32가 CPU에서 훨씬 느리고, 결과 비트도 GPU 경로와 다르다). → `_load_pyannote`가 캐시를 돌려줄 때 `self._pyannote_device`가 'cpu'이고 `ctx.device`가 CPU가 아니며 그 이유가 run 실패(load 때의 이동 불가가 아님)였으면 `_empty_cuda_cache()` 뒤 `pipeline.to(ctx.device)`를 한 번 시도한다. 실패하면 CPU에 두고 그 사실을 기억해 다시 시도하지 않는다. 이동 불가(321-329의 경로)로 CPU에 있는 경우는 그대로 둔다.
- **효과와 무손실 근거**: 한 프로세스에서 여러 파일을 돌리는 경우에만 해당한다. GPU 실패가 한 번 난 뒤의 파일마다 CPU diarization과 GPU diarization의 차이(파일 길이에 비례, 미측정)를 되찾는다. 단일 파일 CLI에는 영향이 없다. (측정 필요) / 실패가 없던 run의 경로는 그대로다. 실패 이후의 파일은 정상 경로(GPU)의 결과로 돌아간다.

#### DIA-17 · `ahead`가 load의 성패와 무관하게 TF32를 꺼서, pyannote가 실패하거나 CPU로 떨어진 run에서 language ID가 prefetch 유무에 따라 달라진다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 correctness-bug · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/diarization.py:133-143; src/audioanalizer/pipeline/stages/diarization.py:321-331; src/audioanalizer/pipeline/runner.py:295-301`
- **내용**: `ahead`는 prefetch thread가 있으면 무조건 `_tf32_off(ctx.device)`를 준다(140-143). 그런데 load가 예외로 끝나 simple로 떨어지거나 pipeline이 CPU로 내려가면(`used = 'cpu'`, 328-329) pyannote는 이 프로세스에서 CUDA의 TF32를 끄지 않는다(`fix_reproducibility`는 CUDA device일 때만 동작). 주어진 순서(prefetch 없음)에서는 language ID가 TF32가 켜진 채 돌므로, docstring의 'computes as it would after this stage'가 이 경로에서 성립하지 않는다. R31은 이 차이가 language confidence의 5번째 자리를 움직인다고 측정했다. → 두 순서가 같은 값을 내도록 규칙을 하나로 정한다. backend가 pyannote이고 device가 CUDA이면 language ID를 순서와 무관하게 항상 `_tf32_off` 안에서 돌린다(runner가 `ahead`의 유무와 상관없이 같은 context를 적용). 이렇게 하면 정상 경로의 출력은 지금과 같고, 저하 경로에서만 prefetch 없는 쪽의 값이 prefetch 있는 쪽과 같아진다.
- **효과와 무손실 근거**: 시간 이득은 없다. 저하 경로(pyannote 가중치 없음, GPU 이동 실패)에서 `diarization.prefetch` on/off 간의 출력 차이(language confidence 약 1e-5 수준)가 없어진다. (정적 추정) / pyannote가 CUDA에서 정상 동작하는 run의 연산 순서와 flag 상태는 그대로다. 달라지는 것은 저하 경로에서 prefetch를 끈 run의 language ID가 TF32 off로 도는 것뿐이며, 이는 결정성 개선이다.

#### LGP-15 · ECAPA 결과의 5번째 자리가 pyannote 실행 여부에 따라 달라진다 (TF32 전역 상태 상속)
- **등급**: 영향 C · 정확성 E2 · 공수 XS · 우선순위 P3 · 분류 correctness-bug · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/diarization.py:133-143,262-277; src/audioanalizer/pipeline/stages/language_id.py:150-183; src/audioanalizer/pipeline/stages/text_metrics.py:885-914`
- **내용**: pyannote가 돌면 TF32가 프로세스 전체에서 꺼진 채 남는다(diarization.py:136-137 주석). LID가 앞서 돌 때는 `_tf32_off`로 맞춘다. pyannote가 돌지 않는 run(diarization backend가 simple이거나 fallback)에서는 ECAPA의 conv가 torch 기본 TF32 설정으로 돈다. R31은 같은 window의 confidence가 0.909195 대 0.909237로 달라짐을 기록했다. → LID와 accent의 `classify_batch` 호출을 항상 `_tf32_off(ctx.device)` 문맥에서 실행해, diarization 경로와 무관하게 FP32로 고정한다.
- **효과와 무손실 근거**: 속도 이득은 없다(ECAPA는 launch-bound). 같은 오디오의 language / accent confidence가 backend 조합과 무관해진다. (정적 추정) / pyannote 경로의 출력은 그대로다. pyannote 없는 GPU run의 confidence는 5번째 자리에서 현행과 달라진다. `min_confidence` 경계의 window는 판정이 뒤집힐 수 있다.

### 6.5.5 조건부 후보 (E3: 출력이 바뀔 수 있어 A/B 규칙으로 동등 이상이 증명될 때만)

#### DIA-09 · 세 local speaker의 mask가 모두 0인 chunk는 ResNet을 돌리지 않고 상수 행으로 채운다
- **등급**: 영향 C · 정확성 E3 · 공수 M · 우선순위 X · 분류 redundant-work · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/diarization.py:402-417`
- **현재 동작**: loop(402-417)는 mask가 전부 0인 chunk(10 s 동안 활성 화자 없음)도 crop하고 batch에 넣어 ResNet을 통과시킨다. weights가 전부 0이면 pooling 결과는 오디오와 무관한 상수 행이다(가정: pyannote의 통계 pooling이 `sequences * weights`만 쓴다). chunk당 비용은 173 ms / 16 = 10.8 ms다(R61).
- **제안**: batch를 채우기 전에 `weights` 합이 0인 chunk를 건너뛰고 결과 배열에서 그 자리를 상수 행으로 채운다. 상수 행은 같은 run에서 계산된 batch의 '합이 0인 화자 행'에서 얻고, 그런 행들이 서로 비트가 같을 때만(NaN이면 전부 NaN일 때만) 건너뛰기를 유지한다. 다르면 건너뛴 chunk를 마지막에 정상 계산한다. 마지막 batch의 padding 규칙(항상 `size`개)은 그대로다.
- **기대 효과**: 산술(173 ms / 16 = chunk당 10.8 ms, 무음 1분당 약 0.65 s)은 맞지만 quick suite 6개 항목에서는 0이다. 10 s 넘는 무음이 긴 녹음에서만 이득이 있어 일반 파일 기준으로는 C, 무음이 많은 긴 파일에서만 B다. (분석가 원추정: 완전 무음 chunk 1개당 10.8 ms, 즉 10 s 이상 이어지는 무음 1분당 약 0.65 s다. quick meeting처럼 말이 촘촘한 녹음에서는 0에 가깝다. 긴 휴지가 있는 녹음에서만 이득이 있다. 측정 필요.; 근거 유형: 정적 추정)
- **무손실 근거**: 건너뛴 chunk의 값은 상수라 같게 만들 수 있다. 다만 남은 chunk의 batch 내 위치가 바뀌어 GEMM 행 위치에 따른 마지막 비트 차이가 생길 수 있다(R57의 class (b)와 같은 종류). MSI에서 embedding을 `array_equal`로 비교해 같으면 E1, 다르면 A/B가 필요하다.
- **잃을 수 있는 것**: 상수 행 가정이 틀리면(pooling이 오디오에 의존하거나 행마다 값이 다르면) guard가 건너뛰기를 끄므로 출력은 지켜지지만 그 run은 조금 느려진다. 코드가 두 단계로 복잡해진다. hook 호출 횟수(`total`)가 달라진다.
- **검증 방법**: test: 가짜 pipeline(지금의 동등성 test 방식)에 무음 chunk를 섞어 결과가 pyannote loop와 `np.array_equal`이어야 한다. MSI에서 긴 무음이 있는 파일로 embedding과 구간을 비교하고 diarization timer를 본다.
- **선행 기록**: R57 (per-chunk 구조와 padding), R61 (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 타당 · 손실 가능 · 판정 조건부(E3). mask가 전부 0이면 pooling 결과가 상수 행이라는 것은 pyannote 소스 미확인 가정이다. chunk 단위로 건너뛰면 남은 chunk의 batch 구성이 바뀌므로 정의상 E3이고, R57에서 구성 변화만으로 embedding의 33-66 %만 비트가 같았던 전례가 있다. 정확한 형태는 batch 전체(연속 16 chunk, 약 25 s 이상 무음)가 무음일 때만 그 batch를 건너뛰는 것이다: 나머지 batch는 입력이 같아 그대로이고, 상수 행은 계산된 0-mask 행들이 서로 비트가 같을 때만 채우며 그런 행이 없으면 무음 batch 하나를 실제로 계산한다. 기존 fake Model은 0-mask 행의 둘째 성분이 오디오에 의존하므로 새 fake와 긴 무음이 든 실제 파일의 MSI 비교(embedding `array_equal`, 구간 동일)가 필요하다. quick suite A/B로는 이득도 손실도 보이지 않으니 무음 항목을 따로 둬야 한다.

### 6.5.6 기각 · 중복

- **DIA-08 · embedding fbank를 batch의 합집합 구간에서 한 번 계산해 chunk별로 잘라 쓴다 (centering 이전 단계만 공유)** (`src/audioanalizer/pipeline/stages/diarization.py:388-397,402-408`): 가정(pyannote 4.0 WeSpeaker 모델: kaldi fbank가 프레임별 연산이고 그 뒤에 chunk 평균을 뺀다)이 맞으면, batch가 덮는 연속 구간의 waveform으로 fbank를 한 번 계산하고 chunk c의 프레임 `[100c : 100c + F]`를 잘라 chunk별로 평균을 뺀 뒤 `model.resnet(fbank, weights)`를 부른다. 파일 끝의 zero padding은 구간 끝에 0을 붙여 재현한다. 모델이 그 구성 요소를 기대한 이름으로 가질 때만 쓰고 아니면 지금 경로를 쓴다. 먼저 fbank 시간이 연산량에 비례하는지(launch 구속이 아닌지) 측정한다. **기각 사유**: 검증 탈락. chunk 간격 1 s(285 chunk, batch 16개가 25 s를 덮음)와 R58, R61 인용은 맞지만, fbank가 프레임별 연산이고 그 뒤에 chunk 평균을 뺀다는 것은 pyannote 소스 미확인 가정이다. FFT batch 크기와 mel 행렬곱의 행 수가 달라져 embedding 마지막 비트가 바뀌고(R57의 class (b)), 이는 AHC와 VBx의 cluster 결정을 뒤집을 수 있어 A/B 없이는 규칙 (1)을 통과하지 못한다. 같은 시간을 LGP-09가 E1으로 겨냥하므로 정확성 위험을 지고 얻을 것이 없다. LGP-09가 기각되고 fbank가 연산량 비례로 측정될 때만 다시 볼 가치가 있다.

- DIA-10 · embedding batch의 `.cpu()` read-back을 한 batch 늦춰 다음 batch의 CPU 준비를 GPU 실행과 겹친다 → **LGP-09**에 병합(같은 변경).

## 6.6 ECAPA 포팅 · 언어 식별

### 6.6.1 알고리즘 분석

**[ECA] ECAPA · 언어 식별**

**ECA: ECAPA-TDNN 포트와 언어 ID 단계**

**구성.** `ecapa.py`는 SpeechBrain EncoderClassifier의 추론 전용 포트다. `language_id.py`는 VAD 영역을 창으로 잘라 창마다 한 번씩 분류한다. 억양 ID(`text_metrics.py:885-914`)가 같은 포트를 화자별로 다시 쓴다.

**창 분할 (`_windows`, language_id.py:224-230).** `min_segment_sec`(1.0 s) 이상인 영역을 `ceil(len/3.0)`개의 등분 창으로 자른다. 창 길이는 1.0-3.0 s의 연속 값이라 표본 수가 거의 모두 다르다. 같은 영역의 창끼리는 표본 수가 1 이내로만 다르므로 frame 수 `1 + N//160`은 대부분 같다. L은 발화 시간/(1.5-3 s) 정도다(회의 5분에 103개).

**창당 계산 (`classify_batch`, ecapa.py:1314-1343).**
- H2D 복사 → `torch.stft`(n_fft 400, hop 160, constant padding) → power → mel matmul → dB와 top_db clip.
- `InputNormalization`(행별 평균, 길이 mask) → `ECAPA_TDNN`(Conv1d 38개: k=5 1개, k=3 21개, k=1 16개; BN 30개; SE 3개; ASP) → head → `torch.max` → label 복호.
- 연산량은 O(F·P)(F ≤ 301 frame, P 약 2,100만 가중치)이지만 GPU에서는 launch-bound다. 창당 kernel launch 316회와 host sync 4회로 14 ms이며 F와 거의 무관하다(R65). 따라서 단계 비용은 O(L)·14 ms로, 발화 1분당 0.3-0.4 s다.
- 창당 약 57 launch는 값이 변하지 않는 연산이다: k=1 conv 앞의 0-padding reflect 복사 16회, 전부 1인 길이 mask를 norm·SE×3·ASP에서 네 번 만들고 곱하는 약 36회, `pow(1)`, `-= 0.0`, `repeat` 2회 등.

**padding batch가 같은 수를 주는가.** `InputNormalization`, `SEBlock`, `AttentiveStatisticsPooling`은 lengths를 받아 mask를 쓴다. `Conv1d`의 reflect padding(767-773)과 BatchNorm은 길이를 모르므로, 행 끝의 padding frame이 dilated conv의 수용 영역을 통해 유효 frame에 섞인다. STFT는 constant padding이라 유효 frame이 그대로이고 top_db의 `amax`도 padding에 영향받지 않는다. 결론: padded batch는 E3이고(R63 확인), padding 없이 가능한 batch는 frame 수가 같은 창을 feature 계산 뒤에 쌓는 것뿐이며 이것도 kernel 선택 때문에 E1이 보장되지 않는다.

**후처리.** `_posterior`는 창마다 107개 label을 Python 루프로 돈다: O(107·L). `smooth_labels`는 짧은 run을 하나 지울 때마다 `_runs`와 run별 합, `np.mean`을 전부 다시 계산한다. 짧은 run 수를 K라 하면 O(K·L + K²)로 이 단위의 유일한 초선형 항이다(단일 언어 파일은 K ≤ 1이라 즉시 반환). `build_language_info`는 O(L log L)이다.

**load (`load_from_snapshot`, 1346-1374).** `snapshot_download`(huggingface_hub import) → 순수 Python YAML 파싱 → 무작위 초기화로 모듈 생성(가중치 약 2,100만 개) → `torch.load` → `load_state_dict` 복사 → `.to(device)`. 실측은 lid 0.29 s, accent 0.27 s(R29). lid 분류기는 단계 인스턴스에 남아 약 85 MB가 STT 내내 CUDA에 있다.

**실행 위치.** `_AHEAD`(runner.py:97-102)로 lid는 pyannote의 import와 load를 기다리는 구간에서 TF32를 끈 채 돈다. torch op마다 GIL을 놓고 다시 잡으므로 GIL-bound인 import thread와 5 ms 단위로 교대해 2.1 s가 4.2-4.5 s가 된다. 지금 front는 import chain이 결정하므로(lid 뒤에도 메인이 약 4 s 대기) lid가 쥔 GIL 시간만큼 import가 늦어진다. 이 단위에서 가장 큰 지렛대다.

**억양 ID.** 화자당 10 s 창 최대 12개를 4개씩 zero-padding batch로 돌린다(forward 3·S회). ASP의 `[4, 3·C, 1001]` 연결 tensor와 그 복사본이 가장 큰 임시 메모리다.

**메모리.** lid 창 하나의 최대 activation은 약 11 MB다. 상주량은 가중치 85 MB와 cuFFT plan(frame 수가 다를 때마다 하나, torch allocator 밖)이다.

### 6.6.2 후보 요약표

| ID | 제목 | 상태 | 영향 | 정확성 | 공수 | 우선순위 | 기대 효과 |
|---|---|---|---|---|---|---|---|
| LME-06 | 단발 CLI 실행에서 언어 ID 분류기를 STT 시작 전에 내려 피크 CUDA의 프런트 잔류분을 줄인다 | 채택 후보 | A | E0 | S | P0 | 상한 134 MB는 pyannote 몫(lru_cache로 유지된다)을 포함한 reserved 값이라 과하다. ECAPA 몫 약 85 MB(가중치 약 2,100만 개 x 4 byte, 직접 확인은 못 했다)가 meeting과 mix_de의 alloc… |
| ECA-05 | k=1 conv 16개 앞의 0-padding reflect 복사를 생략하고 padding 계산을 생성자로 옮긴다 | 채택 후보 | B | E1 | XS | P1 | conv 38개 중 k=1은 16개가 맞다(SERes2Net 3블록 x 4 + mfa + asp.tdnn + asp.conv + fc). 16/316 = 5 %, 창당 약 0.7 ms로 meeting lid host 0.07 s(wall에는 그 이하… |
| ECA-07 | frame 수마다 생기는 cuFFT plan: 단계 끝에서 plan cache를 비우고 생성 비용을 측정한다 | 채택 후보 | B | E0 | XS | P1 | 확인 불가다. frame 수는 min_segment_sec 1.0 / window_sec 3.0(config.py:358-359)에서 101-301의 최대 201가지가 맞고, plan당 workspace를 0.3-1 MB로 가정하면 meeting(1… |
| ECA-04 | 전 길이 입력의 mask 연산을 건너뛰고(norm, SE×3, ASP) mask를 forward당 한 번만 만든다 | 채택 후보 | B | E1 | S | P1 | 없어지는 kernel을 다시 세면 norm 약 11 + SE 6 x 3 + ASP 약 8 = 약 37개로 316의 11-12 %, 창당 약 1.5 ms다. meeting은 lid host 0.16 s이지만 import 대기 구간 안이라 wall 이득… |
| ECA-01 | 언어 ID의 창별 forward를 trace 그래프 한 번 호출로 바꿔 GIL 없이 실행한다(창당 316회의 GIL 반납·재획득 제거) | 채택 후보 | B | E1 | M | P2 | 4.2 - 2.1 = 2 s는 lid가 GIL을 기다린 시간(critical path가 아닌 메인 thread)이지 import가 늦어진 시간이 아니다. import가 당겨지는 상한은 lid가 GIL을 쥔 Python 몫으로, meeting 0.2-… |
| ECA-02 | ECA-01의 대안: 언어 ID 분류 루프를 pyannote 실행(GPU-bound 3.8 s) 옆 thread에서 readback 없이 queue로 돌린다 | 채택 후보 | B | E1 | M | P2 | '최대 2 s'는 근거가 약하다: R39는 메인의 torch op가 import를 기다린다고 했고, runner.py:100-101의 lid-first 이득(meeting 0.7-3.6 s, mix_de 1.2-1.4 s)은 lid 단독 시간(1.4… |
| ECA-08 | 억양 분류기 load를 `TextMetrics.preload`로 옮겨 text_metrics의 critical path에서 뺀다 | 채택 후보 | C | E1 | S | P2 | 상한은 0.27 s(R29)이지만 R37에서 laya load 2.6 s를 옮겨 tail main path가 0.3-0.6 s만 줄었으므로(약 15-20 %), 같은 비율이면 0.04-0.06 s다. fresh CLI의 편차(약 1 s)보다 작아 측… |
| ECA-09 | ECAPA 모듈 생성의 무작위 초기화(가중치 약 2,100만 개)와 `load_state_dict` 복사를 생략한다 | 채택 후보 | C | E1 | S | P2 | load 실측이 lid 0.29 s / accent 0.27 s(R29)이고 그 안에 YAML, torch.load, .to(cuda)가 들어 있어 init + 복사의 몫은 모델당 0.05-0.1 s로 본다. lid의 load는 import 대기 구… |
| ECA-10 | feature와 ASP의 항등 연산 제거: `pow(1)`, `-= 0.0`, `repeat`를 `expand`로, cosine head의 weight 정규화 … | 채택 후보(검증 미완) | C | E1 | XS | P2 | 창당 4-6 launch, 0.2-0.3 ms다. meeting 0.02-0.03 s다. 억양 batch에서는 mean과 std 복사본 `[4, 3072, 1001]` 두 개, 약 98 MB의 임시 메모리가 없어진다(채널 수 확인 필요). |
| ECA-12 | ECAPA의 tensor와 모듈 생성이 프로세스 default dtype에 의존한다: 다른 thread의 transformers 모델 생성과 겹치면 조용히 값이… | 채택 후보(검증 미완) | C | E0 | XS | P2 | 시간 0이다. 결정성과 thread 안전성이 얻어지고 ECA-02와 ECA-08의 선행 조건이 된다. |
| ECA-13 | offline일 때 `_scan_cache`를 먼저 써서 ECAPA load에서 huggingface_hub import와 `snapshot_download`를… | 채택 후보(검증 미완) | C | E0 | XS | P2 | 측정 필요(front에서 `resolve_snapshot` 타이머). huggingface_hub가 아직 import되지 않았다면 0.1-0.3 s, 이미 됐다면 1 ms 미만이다. |
| ECA-14 | hyperparams.yaml을 libyaml 기반 `CSafeLoader`로 읽는다 | 채택 후보(검증 미완) | C | E1 | XS | P2 | load당 20-35 ms 추정, 두 모델이다. 측정 필요. |
| ECA-16 | `_posterior`: `np.exp`를 두 번 계산하고 107개 label의 Python 루프를 창마다 돈다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 창당 약 10-15 µs다. meeting 1-2 ms, 100분 파일 30-40 ms다. |
| ECA-17 | ECAPA 추론의 `torch.no_grad()`를 `torch.inference_mode()`로 바꾼다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | op당 약 1 µs × 32,560 op(meeting) = 약 0.03 s 추정. 측정 필요. |
| ECA-11 | 창당 host 왕복 4회를 줄인다: 영역 단위 업로드, out_prob 한 번만 readback, 버려지는 max와 label 복호 제거 | 채택 후보(검증 미완) | C | E0 | S | P2 | 창당 sync 4회가 1-2회로 줄어 약 0.1 ms다. meeting 약 0.01 s다. 대기 구간에서는 GIL 재획득 횟수도 준다. |
| ECA-15 | `smooth_labels`가 run 하나를 지울 때마다 전체 run, 합, 평균을 다시 계산한다: O(K·L + K²) | 채택 후보(검증 미완) | C | E1 | S | P2 | O(K·L) scan과 K² 수준의 `np.mean`이 없어진다. 100분 파일에서 L=2000, K=200이면 약 0.25 s가 수 ms가 된다. quick meeting은 1 ms 미만이다. |
| ECA-06 | E3 주의: frame 수가 같은 창을 feature 계산 뒤 padding 없이 쌓아 한 번에 분류한다 | 조건부(E3) | A | E3 | M | X | 100분 파일은 창 2-3천 x 14 ms = 28-42 s가 bucket당 batch(상한 16) 160-400회 x 15-20 ms = 3-8 s로 줄어 25-35 s 절감이라는 산식이 맞다(launch-bound라 batch당 host 시간이 … |
| ECA-03 | 언어 ID 분류기(약 85 MB CUDA)를 단계가 끝나면 놓아 STT의 peak CUDA에서 뺀다 | 중복 | A | E0 | XS | - | analyze 경로 두 항목(meeting 4836 MB, mix_de 4614 MB)에서만 peak CUDA(allocated 기준)가 약 85 MB(1.8 %) 줄 것으로 본다. 나머지 네 항목은 bench/run_asr.py:280-297이 같… |
| LGP-12 | ECAPA forward(LID, accent)가 `torch.no_grad`만 쓴다: `inference_mode`로 감싼다 | 중복 | C | E1 | XS | - | ECAPA는 CUDA launch-bound(launch당 약 44 us)라 inference_mode가 줄이는 op당 bookkeeping은 host 시간의 0.5-3 % 정도로 본다: meeting 103창 x 14 ms x 약 1.5 % = 0… |

상태별: 채택 후보 8, 채택 후보(검증 미완) 8, 조건부(E3) 1, 중복 2 (합계 19)

### 6.6.3 채택 후보 상세 (영향 S · A · B)

#### LME-06 · 단발 CLI 실행에서 언어 ID 분류기를 STT 시작 전에 내려 피크 CUDA의 프런트 잔류분을 줄인다
- **등급**: 영향 A · 정확성 E0 · 공수 S · 우선순위 P0 · 분류 memory-vram · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/language_id.py:75-77, 109-118; src/audioanalizer/pipeline/runner.py:62-74, 279-282; src/audioanalizer/cli.py:53; src/audioanalizer/pipeline/stages/__init__.py:20-34`
- **현재 동작**: LID ECAPA는 `self._classifier`에 남아 STT 내내 GPU에 있다. registry 3.5에서 Granite 로드 직전 reserved가 134 MB(pyannote와 LID 잔류)이고, 피크 CUDA 4836 MB는 이 잔류 위에 Granite가 올라간 값이다. 언어 ID 스테이지는 실행당 한 번만 돈다. 이후 스테이지가 `_classifier`를 다시 쓰지 않는다는 점은 확인하지 못한 가정이다.
- **제안**: cli가 run()에 단발 실행 스위치를 넘긴다(LME-08과 같은 스위치). 그때만 STT 스테이지 시작 시점에 `LanguageId._classifier = None`으로 참조를 놓는다. 블록은 torch 캐시로 돌아가 다음 로드가 재사용한다. API 기본값에서는 유지해 다중 실행의 재로드(0.29 s)를 피한다.
- **기대 효과**: 상한 134 MB는 pyannote 몫(lru_cache로 유지된다)을 포함한 reserved 값이라 과하다. ECAPA 몫 약 85 MB(가중치 약 2,100만 개 x 4 byte, 직접 확인은 못 했다)가 meeting과 mix_de의 allocated peak에서 빠져 약 1.8 %이고, 시간 이득은 0이다. (분석가 원추정: analyze 항목(meeting, mix_de)의 피크 CUDA가 최대 134 MB 낮아진다(상한: pyannote 몫을 포함한 reserved 값). ECAPA만의 크기는 측정 필요. 시간 비용은 참조 해제뿐이라 0에 가깝다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 언어 ID의 계산이 끝난 뒤 참조만 놓는다. 이후 연산의 입력과 순서는 같다.
- **잃을 수 있는 것**: 이후 스테이지가 분류기를 다시 쓰면 재로드가 생긴다. `_classifier` 사용처를 먼저 Grep으로 확인해야 한다. 분류기가 순환 참조에 묶여 있으면 refcount로 풀리지 않으므로 freeze 직전의 `gc.collect()`보다 앞에서 놓아야 한다.
- **검증 방법**: 해제 전후의 `torch.cuda.memory_allocated()`와 quick meeting, mix_de의 peak CUDA를 A/B한다. JSON이 동일한지 확인한다.
- **선행 기록**: 없음(잔류 134 MB는 3.5 표의 수치로만 있다) (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 구성상 없음 · 판정 가드 조건부 유지. 미확인이라던 가정은 확인했다: `_classifier`는 language_id.py 안에서만 쓰이고 `load_classifier`에 cache가 없다. 134 MB가 "pyannote와 LID 잔류"라는 귀속은 registry 표에 없는 추정이고, acceptance rule의 지표는 reserved가 아니라 `cuda_peak_alloc_mb`다(이득은 allocated에 그대로 나타난다). guard: (1) 스위치 기본값은 유지로 두고 CLI 단발에서만 켠다. (2) 해제는 runner.py:281-282의 `_freeze_gc` 앞에서 한다(순환 참조가 있으면 freeze 뒤에는 수거되지 않는다). language_id 직후가 더 안전하다. (3) runner가 stage의 선택적 release 메서드를 부르는 식으로 해서 test_language_id.py:119-130(같은 stage는 한 번만 load)을 지킨다. (4) runner.py:69-71의 주석을 고친다. 동등성 테스트는 가짜 분류기의 weakref가 STT 호출 전에 죽는지, 스위치 on/off의 JSON이 같은지, off에서 두 번째 run이 재load하지 않는지를 본다. 해제로 cache slack이 늘어 stt_models.py:204의 조건부 empty_cache 횟수가 달라질 수 있으니 fresh CLI wall도 함께 잰다. A/B harness가 analyze 항목을 어떻게 띄우는지는 확인 불가라서, harness가 스위치를 켜야 이득이 측정된다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 없을 것으로 예상(테스트 필요). 독립 추정: 층별로 세면 ECAPA(C=1024)는 block0 0.31 M + SE-Res2 block 3개 8.1 M + MFA 9.44 M + ASP 1.57 M + fc 1.57 M + classifier 0.19 M = 약 2,120만 개 x 4 byte = 약 85 MB다. 3.5절 표의 134 MB는 allocated가 아니라 Granite load 직전의 reserved 값이다(pyannote 약 32 MB + ECAPA + segment 올림으로 설명된다). `cuda_peak_alloc_mb`는 meeting 4836 -> 약 4751 MB, mix_de 4614 -> 약 4529 MB(-1.8 %)가 된다. utterance set 4개는 run_asr 경로(`[Vad(), LanguageId(), Stt()]`)라 변화가 없다. 시간 이득은 0이다(참조 해제는 1 ms 미만). finding의 `LanguageId._classifier = None`은 class 속성을 쓰는 것이라 `__init__`이 만든 instance 속성에 가려 아무것도 풀리지 않는다: `DEFAULT_STAGES`의 instance에서 `_classifier`와 `_classifier_key`를 함께, runner가 stage의 선택적 release 메서드로 놓아야 한다. 출력은 E0다: `_classify`가 남기는 것은 float와 dict뿐이고(tensor 참조 없음), Granite의 행 묶음은 고정 상수 `ROW_BUDGET`(stt_models.py:464, 484)만 보며 실행 시점의 빈 메모리를 읽지 않으므로 batch 구성이 바뀔 길이 없다. 손실 후보는 속도뿐이다: 풀린 85 MB가 `_trim_cuda_cache`의 512 MB slack 판정(stt_models.py:195-205)을 넘는 시점을 옮겨 `empty_cache` 횟수가 달라질 수 있으니 fresh CLI wall과 `cuda_peak_reserved_mb`를 함께 잰다. guard: 기본값은 유지(stage가 process 단위 singleton이고 test_language_id.py:119-130이 재사용을 요구한다), 해제는 `_freeze_gc` 앞에서(분류기에 순환 참조는 보이지 않지만 안전하게), runner.py:69-71의 주석 수정, 가짜 분류기의 weakref 소멸과 스위치 on/off JSON 동일 테스트. `ab_run.py`가 analyze 항목을 CLI로 띄우는지 `run()`을 직접 부르는지는 확인 불가라서, 직접 부른다면 harness도 스위치를 넘겨야 이득이 측정된다. prefetch, ahead, child, gc freeze와는 충돌하지 않는다(language_id는 main thread에서 끝난 뒤이고 이후 stage가 `_classifier`를 쓰지 않는다: text_metrics의 accent 분류기는 별도 cache다).
- **동일 제안(병합됨)**: ECA-03

#### ECA-05 · k=1 conv 16개 앞의 0-padding reflect 복사를 생략하고 padding 계산을 생성자로 옮긴다
- **등급**: 영향 B · 정확성 E1 · 공수 XS · 우선순위 P1 · 분류 gpu-inference · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/ecapa.py:723-728; src/audioanalizer/ecapa.py:767-773`
- **현재 동작**: `Conv1d.forward`는 호출마다 `get_padding_elem`을 계산하고(forward당 38회) padding이 [0, 0]이어도 `F.pad(mode="reflect")`를 부른다. 38개 conv 중 16개가 k=1이다(tdnn1, tdnn2, SE conv1과 conv2가 3블록, mfa, asp.tdnn, asp.conv, fc). 그 16번은 입력 전체를 복사하는 kernel launch일 뿐이다. 가장 큰 복사는 ASP의 `[B, 3C, L]` 연결 tensor다.
- **제안**: `__init__`에서 padding을 한 번 계산해 저장한다. forward는 `if self._pad[0] or self._pad[1]: x = F.pad(x, self._pad, mode=self.padding_mode)`로 바꾼다.
- **기대 효과**: conv 38개 중 k=1은 16개가 맞다(SERes2Net 3블록 x 4 + mfa + asp.tdnn + asp.conv + fc). 16/316 = 5 %, 창당 약 0.7 ms로 meeting lid host 0.07 s(wall에는 그 이하), set당 0.12-0.14 s, 100분 파일 1.4-2 s다. 억양 batch의 [4, 9216, 1001] 복사 147 MB는 tail의 일시 메모리라 전체 peak CUDA(STT)는 변하지 않는다. (분석가 원추정: 16/316 launch = 5 %, 창당 약 0.7 ms다. meeting 0.07 s(경합 시 약 0.14 s), set당 0.12-0.14 s, 100분 파일 1.4-2 s다. 억양 batch(4×10 s)에서는 `[4, 9216, 1001]` 복사본 약 147 MB 등의 임시 메모리가 사라진다(채널 수는 hparams 확인 필요).; 근거 유형: 로그에서 유도)
- **무손실 근거**: 0-padding reflect의 출력은 입력의 정확한 복사본이므로 conv는 같은 값과 같은 shape에 같은 kernel을 적용한다.
- **잃을 수 있는 것**: 없음. k=1 conv의 입력은 모두 BN, cat, tanh의 출력이라 contiguous이고, 아니더라도 conv가 읽는 값은 같다.
- **검증 방법**: old와 new의 `torch.equal`(CPU, MSI CUDA)과 kernel 수 316에서 300으로의 감소를 확인한다.
- **선행 기록**: R65(launch-bound). 다뤄진 적 없다. (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 유지. get_padding_elem은 상수(in_channels, stride, kernel_size, dilation)만 쓰므로 생성자로 옮기는 것은 E0이고, k=1이면 padding이 [0, 0]이다. k=1 conv의 입력은 모두 새로 만든 contiguous tensor(덧셈, cat, sum, ReLU, tanh, BN의 출력)라 conv가 보는 값, shape, 메모리 배치가 같고, inplace ReLU와의 aliasing 변화도 없다. reflect 0-padding이 실제로 복사 kernel을 띄운다는 것은 torch 내부 동작이라 여기서는 확인 불가이므로 kernel 수 316 -> 300으로 먼저 확인한다. 테스트는 무작위 가중치의 old와 new torch.equal(CPU, MSI CUDA, B=1과 padded B=4)이다.

#### ECA-07 · frame 수마다 생기는 cuFFT plan: 단계 끝에서 plan cache를 비우고 생성 비용을 측정한다
- **등급**: 영향 B · 정확성 E0 · 공수 XS · 우선순위 P1 · 분류 memory-vram · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/ecapa.py:501-514; src/audioanalizer/pipeline/stages/language_id.py:169-177`
- **현재 동작**: `torch.stft`는 `[frames, 400]`의 batched FFT다. PyTorch의 cuFFT plan cache는 batch 크기를 키에 넣으므로 frame 수가 다른 창마다 새 plan이 만들어지고 cache(기본 4096개)에 프로세스 끝까지 남는다. 1-3 s 창의 frame 수는 최대 201가지다. plan의 workspace는 torch allocator 밖이라 `max_memory_allocated`에 보이지 않지만 STT 동안 실제 VRAM을 차지한다. 코드 구조에서 추론한 것이며 실측은 없다.
- **제안**: 먼저 측정한다: lid 뒤의 `torch.backends.cuda.cufft_plan_cache.size`, `clear()` 전후의 nvidia-smi 사용량, 처음 보는 frame 수와 반복 frame 수의 stft 시간. VRAM이 유의하면 단계 끝에서 `cufft_plan_cache.clear()`를 부른다. plan 생성 시간이 유의하면 frame을 고정 행 수 버퍼에 채워 `torch.fft.rfft` 한 plan으로 계산하는 방안을 따로 증명한다(E1).
- **기대 효과**: 확인 불가다. frame 수는 min_segment_sec 1.0 / window_sec 3.0(config.py:358-359)에서 101-301의 최대 201가지가 맞고, plan당 workspace를 0.3-1 MB로 가정하면 meeting(103창)은 30-100 MB, 긴 파일은 최대 60-200 MB의 torch allocator 밖 VRAM이다. 이 값은 측정된 peak CUDA 지표에 잡히지 않을 수 있어 실제 사용량(nvidia-smi)으로만 판정할 수 있다. (분석가 원추정: 측정 필요. 추정: plan당 0.5-1 MB × 수십-200개 = 수십-200 MB의 실제 VRAM, plan 생성은 창당 1 ms 미만이다.; 근거 유형: 측정 필요)
- **무손실 근거**: `clear()`는 cache만 비운다. plan은 필요할 때 같은 인자로 다시 만들어진다.
- **잃을 수 있는 것**: GPU stft를 쓰는 뒤 단계가 plan을 다시 만든다(ms 단위). 추정이 틀려 이득이 0일 수 있다.
- **검증 방법**: 위 세 가지 측정과 quick 6개 항목의 출력 동일을 확인한다. peak는 nvidia-smi의 실제 사용량으로 본다.
- **선행 기록**: 없음 (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 가능 · 판정 가드 조건부 유지. 저장소 쪽 사실(창마다 길이가 다른 torch.stft 호출, frame 수 201가지)은 확인했다. cuFFT plan cache의 키에 batch 크기가 들어가고 기본 한도가 4096이라는 것은 torch 내부 동작이라 이 노트북(torch 없음)에서는 확인 불가이며 finding도 실측이 없다고 밝힌다. clear() 자체는 출력에 영향이 없지만(E0), 같은 프로세스에서 여러 파일을 도는 경우(run_asr의 utterance set, warm run)에는 매번 plan을 다시 만들어 느려질 수 있으므로 plan 생성 시간을 먼저 재야 한다. guard: (1) cufft_plan_cache.size, clear 전후 실제 VRAM, 처음 보는 frame 수와 반복 frame 수의 stft 시간을 측정한다, (2) VRAM이 50 MB 미만이면 버린다, (3) plan 생성이 창당 1 ms 이상이면 clear가 아니라 고정 행 수 버퍼 방식(별도 E1 증명)으로 간다. CPU-only와 model-free에서는 아무 일도 하지 않게 device 조건을 건다.

#### ECA-04 · 전 길이 입력의 mask 연산을 건너뛰고(norm, SE×3, ASP) mask를 forward당 한 번만 만든다
- **등급**: 영향 B · 정확성 E1 · 공수 S · 우선순위 P1 · 분류 gpu-inference · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/ecapa.py:640-650; src/audioanalizer/ecapa.py:683-702; src/audioanalizer/ecapa.py:708-720; src/audioanalizer/ecapa.py:936-947; src/audioanalizer/ecapa.py:964-994; src/audioanalizer/ecapa.py:1124-1138; src/audioanalizer/ecapa.py:1314-1323`
- **현재 동작**: wav_lens가 None이면 `_batch`가 ones를 만든다(1321). InputNormalization, SEBlock 3개, ASP가 각자 그 ones에서 mask를 다시 만들고 곱한다(`lengths*L`, `arange`, `<`, cast, `mask.sum`, `x*mask`; ASP는 `mask == 0`과 `masked_fill`까지). std_norm이 False이면 `ones_like` 두 번, `sqrt`, `clamp`, `/ 1.0`도 실행한다. 창당 316 launch 중 약 37회가 값이 전부 1인 mask와 항등 연산이다.
- **제안**: (a) `ECAPA_TDNN.forward`에서 mask와 total을 한 번 만들어 SE 3개와 ASP에 넘긴다(어떤 lengths에도 같은 값의 재사용). (b) host에서 wav_lens가 None임을 아는 호출은 `full=True`로 넘긴다. norm은 `mean = x.sum(1, keepdim=True) / n_dev; return x - mean`(std_norm False), SE는 `s = x.sum(2, keepdim=True) / n_dev`, ASP는 `inv = one_dev / n_dev`를 `mask/total` 자리에 쓰고 `masked_fill`을 생략한다. `n_dev`는 값이 L인 device float32 tensor로 forward당 한 번 만든다. 기존 `lengths is None`의 `x.mean` 분기(944)는 쓰지 않는다.
- **기대 효과**: 없어지는 kernel을 다시 세면 norm 약 11 + SE 6 x 3 + ASP 약 8 = 약 37개로 316의 11-12 %, 창당 약 1.5 ms다. meeting은 lid host 0.16 s이지만 import 대기 구간 안이라 wall 이득은 0.05-0.16 s, utterance set 0.25-0.3 s, 100분 파일(창 2-3천) 3-5 s로 본다(launch당 비용이 같다는 가정, kernel 수 실측 필요). (분석가 원추정: 약 35/316 launch = 11 %, 창당 약 1.5 ms다. meeting 103창 0.16 s(대기 구간 경합 시 약 2배), mix_de 0.07 s, utterance set 2.3-2.8 s × 0.11 = 0.25-0.3 s, 100분 파일(창 2-3천) 3-5 s다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: mask 값이 정확히 1.0이라 `x*mask == x`, `x/1.0 == x`가 비트 단위로 성립하고, 남는 sum과 div kernel은 같은 shape와 같은 값에 그대로 적용된다. CUDA에서 Python 스칼라로 나누면 역수 곱 경로가 되어 1 ulp 달라질 수 있으므로 반드시 device tensor로 나눈다.
- **잃을 수 있는 것**: 길이가 섞인 batch(억양 ID의 padded batch)에는 (b)를 쓰면 안 되므로 host 조건으로만 분기한다. std_norm 값은 두 snapshot의 hyperparams.yaml에서 확인해야 한다.
- **검증 방법**: 테스트: 무작위 가중치로 old와 new의 `torch.equal`(B=1 여러 길이, B=4 동일 길이; 혼합 길이는 (a)만)을 CPU와 MSI CUDA에서 본다. R65 방식의 kernel 수가 316에서 약 280으로 주는지와 opt-lid-prof 타이머를 확인한다.
- **선행 기록**: R65(open lead 11의 창당 복사와 sync). 다뤄진 적 없다. (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 인용된 코드는 모두 맞다: _batch가 ones를 만들어(1321) SE는 항상 mask 분기(938-942)로 가고, norm / SE x 3 / ASP가 각자 mask를 다시 만든다. 값이 1인 mask 곱, / 1.0, 전부 False인 masked_fill은 NaN, inf, -0.0에서도 비트 단위 항등이고, 남는 sum과 div는 같은 값과 같은 shape의 contiguous tensor에 적용된다(norm 입력은 torch.max의 출력, SE 입력은 BN의 출력). guard: n_dev는 dtype을 명시한 device float32 tensor로 만들고(default dtype 경합, ECA-12), 길이가 섞인 batch(억양 ID)에는 (a)만 적용하며, (a)에는 블록마다 L이 같다는 assert를 둔다. std_norm False는 tests/test_ecapa.py:37의 합성 yaml로만 확인되므로 실제 두 snapshot의 hyperparams.yaml 확인이 선행이고, std_norm True이면 기존 경로로 가야 한다. 테스트는 old와 new의 torch.equal(B=1 여러 길이, B=4 동일 길이, 혼합 길이, CPU와 MSI CUDA)이다.

#### ECA-01 · 언어 ID의 창별 forward를 trace 그래프 한 번 호출로 바꿔 GIL 없이 실행한다(창당 316회의 GIL 반납·재획득 제거)
- **등급**: 영향 B · 정확성 E1 · 공수 M · 우선순위 P2 · 분류 concurrency · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/language_id.py:169-182; src/audioanalizer/ecapa.py:708-720; src/audioanalizer/ecapa.py:1314-1343; src/audioanalizer/pipeline/runner.py:97-102`
- **현재 동작**: `_classify`는 창마다 `classifier.classify_batch(wav)`를 eager로 호출한다. 창당 kernel launch 316회, host sync 4회이고(R65) torch op 하나마다 GIL을 놓았다가 다시 잡는다. `_AHEAD`로 pyannote import(자기 thread에서 GIL-bound)를 기다리는 구간에서 돌기 때문에 단독 2.1 s가 4.2-4.5 s가 된다(R31, R65). 지금 front는 import chain이 결정하므로(lid 뒤에도 메인이 약 4 s 대기) lid가 쥔 GIL 시간만큼 import가 늦어진다.
- **제안**: load 직후 `compute_features -> mean_var_norm -> embedding_model -> classifier`(wav_lens=None 경로)를 `torch.jit.trace`로 한 그래프로 만든다. `torch.jit.optimized_execution(False)` 아래에서 창마다 그 그래프를 한 번 호출한다(호출 전체가 GIL 밖에서 돈다). 창 오디오는 영역 단위로 한 번만 device에 올려 slice하고, 창별 out_prob는 device에 둔 채 마지막에 `torch.cat` 후 한 번만 `.cpu()` 한다. score, index, label은 host에서 같은 float32 행으로 구한다(ECA-11). trace가 실패하거나 TracerWarning이 나면 지금의 eager 경로로 fallback한다.
- **기대 효과**: 4.2 - 2.1 = 2 s는 lid가 GIL을 기다린 시간(critical path가 아닌 메인 thread)이지 import가 늦어진 시간이 아니다. import가 당겨지는 상한은 lid가 GIL을 쥔 Python 몫으로, meeting 0.2-0.6 s에서 trace 비용 0.2-0.5 s를 빼면 0에 가깝고, 창이 몇 개뿐인 짧은 clip은 trace 비용만큼 느려진다. 실질 이득은 lid가 critical path에 있는 run_asr set과 긴 파일의 창당 dispatch 절감(가정 1.4-4 ms, 100분 3.5-10 s)인데 실측이 없다. (분석가 원추정: 메인 thread의 GIL 재획득이 창당 316회 이상에서 1-2회로 준다. import가 순수 GIL-bound라면 front가 최대 lid의 현재 GIL 몫만큼 당겨진다: meeting 4.2 - 2.1 = 약 2 s, mix_de 2.36 - 1.13 = 약 1.2 s. trace 비용(창 하나의 forward와 그래프 구성, 0.1-0.3 s 추정)을 빼야 한다. 측정 필요.; 근거 유형: 측정 필요)
- **무손실 근거**: trace는 같은 ATen op를 같은 순서와 같은 인자로 재생하므로 kernel이 같다. optimized_execution(False)로 fusion과 연산 재배열을 막는다. 동적 길이가 상수로 굳지 않았는지는 여러 길이의 bit 비교 테스트로 증명한다.
- **잃을 수 있는 것**: trace가 길이를 상수로 굳히면 틀린 값이 나온다(테스트와 fallback으로 막는다). trace 시간은 프로세스마다 든다. `optimized_execution`이 thread 범위인지 torch 2.14에서 확인해야 한다(Silero worker에 영향이 없어야 한다). TorchScript 첫 호출 profiling(R46)이 꺼지는지도 확인해야 한다.
- **검증 방법**: 테스트: 임의 가중치의 두 head에서 0.5-3 s 여러 길이에 대해 traced와 eager의 `torch.equal`(CPU, MSI CUDA TF32 off). A/B: cli_wall.ps1로 front(프로세스 시작부터 STT까지)와 language_id, diarization 단계 초를 재고, quick 6개 항목의 출력 차이 0 그룹을 확인한다.
- **선행 기록**: R31, R39, R64, R65, R46. 새 각도: sync 절약(R64, 20 ms)이 아니라 import thread에서 빼앗는 GIL 시간의 제거다. (검증: 기각 이력 있으나 새 각도)
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 가능 · 판정 가드 조건부 유지. 코드 사실(창별 eager 호출, _AHEAD로 대기 구간에서 실행)은 맞지만 이득 산식이 틀렸다: R39는 메인의 torch op가 import를 기다린다고 기록했고, runner.py:100-101의 lid-first 이득이 lid 단독 시간과 비슷해 import의 지연분은 작다. 지금 코드는 trace에 부적합하다: length_to_mask의 torch.as_tensor(720)는 TracerWarning을 내고 len(length)(714)와 assert는 상수로 굳으므로, finding의 규칙('TracerWarning이면 eager')대로면 항상 fallback이라 ECA-04의 full-length 경로가 선행 조건이다. 손실 시나리오: 프로세스마다 드는 trace 시간(check_trace 포함) 때문에 fleurs 같은 짧은 clip이 느려지고(규칙 3), 길이가 상수로 굳으면 값이 틀린다. guard: 창 수가 임계 이상일 때만 trace하고, 0.5-3 s 여러 길이에서 traced와 eager의 torch.equal(CPU, MSI CUDA TF32 off)을 보며, optimized_execution이 thread 범위인지 확인한다(확인 불가). 먼저 lid를 끈 run과의 import thread 시간 차이, trace 시간, eager 대 traced의 창당 host 시간을 재고 이득이 없으면 버린다.

#### ECA-02 · ECA-01의 대안: 언어 ID 분류 루프를 pyannote 실행(GPU-bound 3.8 s) 옆 thread에서 readback 없이 queue로 돌린다
- **등급**: 영향 B · 정확성 E1 · 공수 M · 우선순위 P2 · 분류 concurrency · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/runner.py:97-102; src/audioanalizer/pipeline/runner.py:153-192; src/audioanalizer/pipeline/runner.py:296-301; src/audioanalizer/pipeline/stages/language_id.py:150-183; src/audioanalizer/pipeline/stages/diarization.py:133-143; src/audioanalizer/pipeline/stages/diarization.py:262-277`
- **현재 동작**: lid는 import 대기 구간에서 돌지만 두 thread가 GIL 하나를 나눠 쓰므로 front는 대략 import의 GIL 작업 + lid의 GIL 작업 + pyannote 실행 3.76-3.81 s다. pyannote 실행 중에는 메인이 GPU sync에서 GIL을 놓고 기다리는데(ResNet이 3.8 s 중 3.1 s) 그 host 시간은 비어 있다.
- **제안**: diarization의 prefetch가 진행 중이면 lid를 대기 구간이 아니라 pyannote 실행 시작과 함께 `_Beside`와 같은 방식의 thread에서 돌린다(context 얕은 복사, `language`를 요구하는 stt 앞에서 join). thread 시작 전에 TF32 두 플래그를 False로 두고 둘이 다 끝날 때까지 복원하지 않는다. 오디오는 한 번만 올리고(pinned, non_blocking) 모든 창의 forward를 readback 없이 queue한 뒤 끝에서 한 번 읽는다. ECA-01과 같은 약 2 s를 노리므로 이득은 합산되지 않는다.
- **기대 효과**: '최대 2 s'는 근거가 약하다: R39는 메인의 torch op가 import를 기다린다고 했고, runner.py:100-101의 lid-first 이득(meeting 0.7-3.6 s, mix_de 1.2-1.4 s)은 lid 단독 시간(1.4-2.1 s, 0.7-1.1 s)과 거의 같아 import가 lid 때문에 늦어지는 몫은 작다. quick 항목은 0-0.5 s에서 pyannote 실행과의 경합분을 뺀 값으로 본다. 100분 파일에서는 import가 끝난 뒤의 lid(창 2-3천 x 14 ms = 28-42 s)를 pyannote 실행 옆에 숨길 수 있어 20-30 s가 가능하지만 실측이 없다. (분석가 원추정: 최대 meeting 약 2 s, mix_de 약 1.2 s(lid의 GIL 몫이 import 구간에서 빠진다). lid의 GPU 시간이 diarization 실행에 더해지는 몫(창당 14 ms 중 일부, R64)을 빼야 한다. 측정 필요.; 근거 유형: 측정 필요)
- **무손실 근거**: 같은 입력, 같은 kernel, 같은 TF32 상태(원래 순서인 diarization 뒤의 lid와 같은 플래그)로 계산한다. 두 단계는 서로의 출력을 읽지 않는다(runner.py:101).
- **잃을 수 있는 것**: 기본 CUDA stream이 FIFO라 lid kernel이 ResNet batch 뒤에 줄을 서고, launch queue가 차면 host가 막힐 수 있다. pyannote의 sync가 lid kernel까지 기다린다. TF32 플래그는 프로세스 전역이라 복원 시점이 틀리면 R31의 5번째 자리 변화가 재현된다. default dtype 경합은 ECA-12가 선행 조건이다.
- **검증 방법**: test_e2e_model_free.py:238-329 방식의 beside 테스트(경고와 단계 시간의 위치 동일)를 추가한다. MSI A/B로 출력 차이 0, cli_wall의 front, diarization 실행 3.76-3.81 s가 늘지 않는지를 확인한다.
- **선행 기록**: R31, R32, R39, R64. 새 각도: R64의 queue를 sync 절약이 아니라 다른 GPU-bound 단계와의 겹침에 쓴다. R39의 사유(대기 구간은 GIL-bound)와 같은 방향으로 torch 작업을 그 구간 밖으로 뺀다. (검증: 기각 이력 있으나 새 각도)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 가능 · 판정 가드 조건부 유지. E0 주장은 과하다: 프로세스 전역인 TF32 플래그 아래 두 thread가 GPU를 같이 쓰므로 E1(테스트 필요)이다. 손실 시나리오: (1) 지금의 ahead는 lid가 끝나면 플래그를 복원하는데(diarization.py:143, 262-277), 이 복원이 lid thread에서 pyannote 실행 도중에 일어나면 ResNet이 TF32 on으로 돌아 DER이 바뀔 수 있다, (2) pyannote가 GPU에서 실패해 CPU로 재시도하거나 simple로 fallback할 때 뒤 단계가 보는 플래그 상태가 직렬 경로와 달라질 수 있다, (3) 새 thread의 cuDNN / cuBLAS handle과 '오디오 전체 pinned 업로드'(100분 = 384 MB)가 실제 VRAM을 늘린다, (4) pyannote 실행 3.76-3.81 s가 lid의 GPU / GIL 몫만큼 늘어난다. guard: 플래그는 runner가 한 곳에서 잡고 두 단계가 모두 끝난 뒤 직렬 경로와 같은 값으로 놓고, 업로드는 영역 단위로 하며, ECAPA load는 메인에 둔다(_dtypelock, ECA-12). 먼저 lid를 끈 run에서 import thread 시간이 얼마나 줄어드는지와 60-100분 파일의 lid, pyannote 실행 시간을 재고, quick에서 느려지는 항목이 있거나 긴 파일 이득이 없으면 버린다.

### 6.6.4 채택 후보 (영향 C: 미세 최적화 · 코드 건강)

#### ECA-08 · 억양 분류기 load를 `TextMetrics.preload`로 옮겨 text_metrics의 critical path에서 뺀다
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 model-lifecycle · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/text_metrics.py:352-358, 378-380, 407-433, 467-477, 845-849; src/audioanalizer/pipeline/runner.py:139-142, 203-212, 279; src/audioanalizer/ecapa.py:154, 203, 499, 1285; src/audioanalizer/text/sentiment.py:51-83`
- **내용**: 억양 분류기는 text_metrics `_run`의 F 단계에서 첫 화자가 필요로 할 때 메인 thread에서 load된다(R29: 0.27 s). tail의 critical path 위다. `preload`는 prosody 시작 시점에 불리고 지금은 sentiment 모델만 미리 올린다. → `preload`에서 화자별 `_speaker_language`와 `accent_model_for`로 필요한 (model, device)를 구한다(STT 결과가 이미 있다). preload thread에서 `_accent_cache`에 load한다(lock을 두고, `_accent_classifier`는 진행 중인 load를 기다린다). preload가 실패하면 본 호출이 지금처럼 다시 시도한다. ECA-12(명시적 dtype)가 선행 조건이다.
- **효과와 무손실 근거**: 상한은 0.27 s(R29)이지만 R37에서 laya load 2.6 s를 옮겨 tail main path가 0.3-0.6 s만 줄었으므로(약 15-20 %), 같은 비율이면 0.04-0.06 s다. fresh CLI의 편차(약 1 s)보다 작아 측정으로 증명하기 어렵고, 기본 설정에서는 영어 화자가 있는 analyze 실행에만 해당한다. (측정 필요) / 같은 load를 같은 인자로 일찍 할 뿐이다. cache 키 (model, device)도 같다.
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 가능 · 판정 가드 조건부 유지. 현재 동작(F 단계에서 main thread가 load, preload는 sentiment만)은 맞다. "GIL을 거의 잡지 않는다"는 근거가 약하다: hyperparams는 순수 Python `yaml.SafeLoader`로 읽고(ecapa.py:154, 203) 모듈 생성도 Python이다. 손실 시나리오: (1) `torch.hamming_window`(ecapa.py:499) 등이 default dtype을 쓰므로 main thread의 AST float16 생성과 겹치면 분류기가 float16으로 만들어져 값이 조용히 바뀐다(_dtypelock.py:20-22가 금지하는 형태). ECA-12나 `_dtypelock.holding()`이 필수인데, lock을 잡으면 AST 생성이 그만큼 기다려 이득이 줄어든다. (2) preload가 `_accent`의 조건(backend, model, audio, window 유무)을 다 재현하지 않으면 쓰이지 않을 모델을 올린다. (3) preload의 일시적 실패(OOM 등)를 `_accent_cache`에 실패로 저장하면 accent가 note로 바뀌므로 실패는 저장하지 않는다. (4) ECAPA 무작위 초기화의 RNG 소비 순서가 laya build와 바뀐다. (5) tail에서 load의 일시 RAM이 겹쳐 peak RAM이 오를 수 있고, AST load가 느려질 수 있다(R32의 부작용). ECA-12와 ECA-09를 먼저 하고, meeting tail의 main path를 fresh CLI 세 번으로 잰 뒤 편차 안이면 버린다.

#### ECA-09 · ECAPA 모듈 생성의 무작위 초기화(가중치 약 2,100만 개)와 `load_state_dict` 복사를 생략한다
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 model-lifecycle · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/ecapa.py:756-765; src/audioanalizer/ecapa.py:791-797; src/audioanalizer/ecapa.py:813; src/audioanalizer/ecapa.py:1154-1155; src/audioanalizer/ecapa.py:1208-1215; src/audioanalizer/ecapa.py:1242-1256; src/audioanalizer/ecapa.py:1356`
- **내용**: `_build`는 `nn.Conv1d`, `nn.Linear`의 기본 kaiming 초기화와 cosine head의 `xavier_uniform_`으로 난수를 채운다. `load_state_dict(strict=True)`가 그 위에 85 MB를 다시 복사한다. 난수 생성과 복사는 버려지는 일이고 임시 RAM은 가중치의 2배다. lid와 accent에서 각각 한 번씩 일어난다(load 0.29 / 0.27 s, R29). → `torch.nn.utils.skip_init`으로 Conv1d, Linear, BatchNorm1d를 만들고 cosine head의 `xavier_uniform_` 호출을 뺀다. `module.load_state_dict(state, strict=True, assign=True)`로 복사 대신 대입한다.
- **효과와 무손실 근거**: load 실측이 lid 0.29 s / accent 0.27 s(R29)이고 그 안에 YAML, torch.load, .to(cuda)가 들어 있어 init + 복사의 몫은 모델당 0.05-0.1 s로 본다. lid의 load는 import 대기 구간에 숨어 wall 이득이 0이고, accent 몫 0.05-0.1 s만 tail critical path에 남는다(ECA-08이 채택되면 0). 임시 RAM -85 MB는 front와 tail에서 생겨 peak RAM(STT)과 무관하다. (정적 추정) / strict load가 모든 parameter와 buffer를 덮어쓰므로 모델의 값은 같다. 다만 torch 기본 CPU generator의 소비량이 달라진다. Whisper의 sampling은 `fork_rng`와 `manual_seed`로 격리돼 있고(stt_models.py:1137-1145), pyannote load가 다른 thread에서 같은 generator를 소비하므로 지금도 stream 위치는 스케줄에 의존한다.
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 'stream 위치가 지금도 스케줄에 의존한다'는 논거는 틀렸다: thread가 섞여도 소비 총량이 같아 최종 위치는 결정적이고, skip_init은 그 위치를 바꾼다. src에서 기본 generator를 읽는 곳은 fork_rng + manual_seed로 격리된 Whisper sampling(stt_models.py:1137-1144)뿐이고 나머지 generate는 모두 do_sample=False라 src 안의 손실은 없지만, third-party(pyannote, laya)는 quick A/B의 출력 차이 0으로 배제해야 한다. guard: (1) build_modules는 무작위 가중치를 계속 줘야 하므로(tests/test_ecapa.py:330-370) skip_init은 load_from_snapshot 경로에서만 쓴다, (2) parameter가 있는데 load되지 않은 모듈은 초기화되지 않은 메모리가 남으므로 EcapaLoadError로 막는다, (3) assign=True는 checkpoint의 dtype이 float32이고 shape이 같을 때만 쓰고 아니면 지금의 복사로 간다. 테스트는 old와 new의 state_dict 전체와 분류 출력의 torch.equal이고, _build 타이머를 먼저 재서 0.05 s 미만이면 버린다.

#### ECA-10 · feature와 ASP의 항등 연산 제거: `pow(1)`, `-= 0.0`, `repeat`를 `expand`로, cosine head의 weight 정규화 재계산
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/ecapa.py:519-522; src/audioanalizer/ecapa.py:588-589; src/audioanalizer/ecapa.py:983-985; src/audioanalizer/ecapa.py:1164`
- **내용**: `spectral_magnitude`는 power=1에서 `spectr.pow(1)`로 전체 복사를 한다. `_amplitude_to_DB`는 `db_multiplier`가 0인데도 `x_db -= 0.0`을 실행한다. ASP는 mean과 std를 `repeat(1, 1, L)`로 실체화한 뒤 `torch.cat`으로 다시 복사한다. `CosineClassifier`는 호출마다 고정된 `self.weight`를 `F.normalize`한다. → `power == 1`이면 pow를 건너뛴다. `multiplier * db_multiplier == 0.0`이면 뺄셈을 건너뛴다. `repeat`를 `expand(-1, -1, L)`로 바꾼다. 정규화한 weight는 eval 분류기에서 한 번 계산해 보관한다(weight의 `_version`과 device가 바뀌면 다시 계산한다).
- **효과와 무손실 근거**: 창당 4-6 launch, 0.2-0.3 ms다. meeting 0.02-0.03 s다. 억양 batch에서는 mean과 std 복사본 `[4, 3072, 1001]` 두 개, 약 98 MB의 임시 메모리가 없어진다(채널 수 확인 필요). (정적 추정) / `pow(x, 1)`과 `x - 0.0`은 항등이다. cat은 expand view에서 같은 값을 읽는다. 상수 입력의 normalize는 같은 값을 낸다.

#### ECA-12 · ECAPA의 tensor와 모듈 생성이 프로세스 default dtype에 의존한다: 다른 thread의 transformers 모델 생성과 겹치면 조용히 값이 바뀐다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 correctness-bug · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/ecapa.py:499; src/audioanalizer/ecapa.py:564-577; src/audioanalizer/ecapa.py:643; src/audioanalizer/ecapa.py:973; src/audioanalizer/ecapa.py:1321; src/audioanalizer/ecapa.py:756-765`
- **내용**: `torch.hamming_window`, `torch.linspace`, `torch.zeros`, `torch.ones`, `nn.Conv1d` 등이 dtype 없이 만들어진다. transformers 5.22.2는 모델을 만드는 동안 프로세스 전역 default dtype을 바꾼다(1.4절, `_dtypelock.py`). 이 파일과 두 호출부(language_id.py:109-118, text_metrics.py:845-849)에는 lock이 보이지 않는다. 겹치면 분류 중의 `ones`가 fp16이 되어 ASP의 `mask / total`이 반정밀 1/L이 되거나(통계가 약 1e-4 수준으로 이동), half parameter로 분류 시점에 dtype 오류가 난다(load의 catch 밖이라 STAGE_FAILED). → 모든 생성에 dtype을 명시한다: `torch.hamming_window(n, dtype=torch.float32)`, `torch.linspace(..., dtype=torch.float32)`, `torch.zeros(1, dtype=torch.float32)`, `torch.ones(n, device=..., dtype=x.dtype)`, 모듈 생성자에는 `dtype=torch.float32`를 넘긴다(또는 ECA-09의 `assign=True`).
- **효과와 무손실 근거**: 시간 0이다. 결정성과 thread 안전성이 얻어지고 ECA-02와 ECA-08의 선행 조건이 된다. (정적 추정) / default dtype이 float32인 지금의 정상 경로에서는 같은 dtype과 같은 값이 만들어진다.

#### ECA-13 · offline일 때 `_scan_cache`를 먼저 써서 ECAPA load에서 huggingface_hub import와 `snapshot_download`를 뺀다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 import-startup · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/ecapa.py:418-455; src/audioanalizer/ecapa.py:458-470`
- **내용**: `resolve_snapshot`은 offline(기본 True)이어도 `from huggingface_hub import snapshot_download`를 실행한다. lid의 load는 front에서 pyannote thread가 같은 패키지를 import하는 동안 메인 thread에서 일어나므로 import 비용이나 모듈 lock 대기를 치를 수 있다. `_scan_cache`는 같은 폴더(refs/main의 commit, 없으면 가장 새 snapshot)를 순수 Python으로 찾는다. → `offline`이 True이면 `_scan_cache(repo_id, cache_dir)`를 먼저 부르고, None일 때만 기존 hub 경로(오류 메시지 포함)로 간다. offline이 False이면 지금과 같다.
- **효과와 무손실 근거**: 측정 필요(front에서 `resolve_snapshot` 타이머). huggingface_hub가 아직 import되지 않았다면 0.1-0.3 s, 이미 됐다면 1 ms 미만이다. (측정 필요) / `local_files_only=True`의 `snapshot_download`는 refs/main의 commit 폴더를 돌려준다. 그 폴더에 yaml이 없거나 ref가 없으면 기존 코드도 `_scan_cache`로 떨어지므로 offline의 모든 경우에 같은 폴더가 나온다.

#### ECA-14 · hyperparams.yaml을 libyaml 기반 `CSafeLoader`로 읽는다
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 import-startup · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/ecapa.py:154-156; src/audioanalizer/ecapa.py:178-180; src/audioanalizer/ecapa.py:203`
- **내용**: `_HparamsLoader`는 순수 Python `yaml.SafeLoader`를 상속한다. 파싱은 load마다(lid, accent) GIL을 쥔 채 수십 ms가 걸리고 front의 대기 구간에서는 경합으로 늘어난다. → `yaml.CSafeLoader`가 있으면 그것을 상속하고 없으면 SafeLoader를 쓴다. `!ref`, `!copy`, `!` 생성자 등록은 그대로다.
- **효과와 무손실 근거**: load당 20-35 ms 추정, 두 모델이다. 측정 필요. (정적 추정) / scanner와 parser만 C 구현으로 바뀌고 생성자(SafeConstructor와 등록한 tag 처리)는 같다. 유효한 YAML에서는 같은 node가 나온다.

#### ECA-16 · `_posterior`: `np.exp`를 두 번 계산하고 107개 label의 Python 루프를 창마다 돈다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 vectorization · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/language_id.py:200-221`
- **내용**: 210행의 판정에서 `np.exp(row).sum()`을 구한 뒤 211행에서 `np.exp(row)`를 다시 계산한다. 216-218행은 창마다 107개 원소를 `zip(strict=True)`로 돌며 floor를 비교한다. 살아남는 항목은 보통 1-5개다. → `e = np.exp(row)`를 한 번 계산해 판정과 p에 함께 쓴다. `p = p / p.sum()` 뒤 `for i in np.flatnonzero(p >= _POSTERIOR_FLOOR)`만 돌며 `post[labels[i]] = post.get(labels[i], 0.0) + float(p[i])`로 누적한다.
- **효과와 무손실 근거**: 창당 약 10-15 µs다. meeting 1-2 ms, 100분 파일 30-40 ms다. (정적 추정) / 같은 `exp` 값을 재사용한다. 살아남는 원소를 같은 index 오름차순으로 같은 덧셈으로 누적한다.

#### ECA-17 · ECAPA 추론의 `torch.no_grad()`를 `torch.inference_mode()`로 바꾼다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 gpu-inference · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/ecapa.py:1328; src/audioanalizer/ecapa.py:1339; src/audioanalizer/pipeline/stages/text_metrics.py:901`
- **내용**: `encode_batch`와 `classify_batch`는 `torch.no_grad()` 아래에서 돈다. op마다 version counter와 autograd dispatch key 처리가 남는다(창당 약 316 op). → 두 메서드의 context를 `torch.inference_mode()`로 바꾼다. 결과 tensor를 autograd에 넘기는 호출부는 없다(파이프라인은 곧바로 numpy로 바꾼다).
- **효과와 무손실 근거**: op당 약 1 µs × 32,560 op(meeting) = 약 0.03 s 추정. 측정 필요. (정적 추정) / 같은 kernel을 같은 입력으로 호출한다. autograd 장부만 빠진다.
- **동일 제안(병합됨)**: LGP-12

#### ECA-11 · 창당 host 왕복 4회를 줄인다: 영역 단위 업로드, out_prob 한 번만 readback, 버려지는 max와 label 복호 제거
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 gpu-inference · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/language_id.py:176-182; src/audioanalizer/pipeline/stages/language_id.py:206; src/audioanalizer/ecapa.py:401-405; src/audioanalizer/ecapa.py:1323; src/audioanalizer/ecapa.py:1338-1343; src/audioanalizer/pipeline/stages/text_metrics.py:902`
- **내용**: 창마다 pageable H2D 복사(sync 포함), `float(score[0])`, `decode_torch`의 `int(element)`, `_posterior`의 `.cpu()`로 sync가 4회 난다(R65). 억양 경로는 `_score, _index, _labels`를 버리면서도 batch마다 `torch.max`, 행별 `int()` sync 4회, label 복호를 치른다. → `EcapaClassifier`에 out_prob만 돌려주는 진입점을 둔다. lid는 영역 오디오를 한 번 올려 device에서 slice한다. out_prob 행을 한 번만 `.cpu()` 해서 conf를 `float(row32.max())`로 구한다. index는 같은 전송에 실어 오고 code는 `_label_codes`의 표로 구한다. `decode_torch`는 `x.tolist()` 한 번으로 바꾼다.
- **효과와 무손실 근거**: 창당 sync 4회가 1-2회로 줄어 약 0.1 ms다. meeting 약 0.01 s다. 대기 구간에서는 GIL 재획득 횟수도 준다. (정적 추정) / float32 행의 max는 그 원소 중 하나라 값이 같다. label은 같은 식(179행과 195행)으로 만든 표에서 나온다. index는 device의 `torch.max` 결과를 그대로 쓴다.

#### ECA-15 · `smooth_labels`가 run 하나를 지울 때마다 전체 run, 합, 평균을 다시 계산한다: O(K·L + K²)
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 algorithmic-complexity · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/language_id.py:250-277; src/audioanalizer/pipeline/stages/language_id.py:280-292`
- **내용**: while 루프 한 번에 `_runs(labels)`(O(L)), run별 발화 합(O(L)), 짧은 run마다 `np.mean`을 부르는 `min`의 key를 계산하고 run 하나만 지운다. `min_dwell_sec`(4 s)보다 짧은 run이 K개이면 반복이 K회라 O(K·L)의 scan과 약 K²/2회의 `np.mean`이 든다. 단일 언어 파일은 run이 하나라 즉시 반환한다. → run 목록과 run별 (speech, mean_conf)를 한 번 계산해 유지한다. run d를 지우면 d-1과 d+1이 같은 언어일 때만 합치고, 합친 run의 speech와 mean은 지금과 같은 식으로 창 순서대로 처음부터 다시 계산한다. 선택은 지금의 key `(speech, mean, 위치)`의 min을 그대로 쓴다.
- **효과와 무손실 근거**: O(K·L) scan과 K² 수준의 `np.mean`이 없어진다. 100분 파일에서 L=2000, K=200이면 약 0.25 s가 수 ms가 된다. quick meeting은 1 ms 미만이다. (정적 추정) / 영향받지 않는 run의 합과 평균은 같은 원소와 같은 순서라 값이 같다. 합친 run은 같은 식으로 다시 계산한다. 위치 순서는 제거 뒤에도 단조라 tie-break가 같다.

### 6.6.5 조건부 후보 (E3: 출력이 바뀔 수 있어 A/B 규칙으로 동등 이상이 증명될 때만)

#### ECA-06 · E3 주의: frame 수가 같은 창을 feature 계산 뒤 padding 없이 쌓아 한 번에 분류한다
- **등급**: 영향 A · 정확성 E3 · 공수 M · 우선순위 X · 분류 batching · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/language_id.py:169-182; src/audioanalizer/pipeline/stages/language_id.py:224-230; src/audioanalizer/ecapa.py:1325-1343; scripts/finetune/ecapa_embed.py:188-199`
- **현재 동작**: 창마다 forward를 한 번씩 한다(L회 × 14 ms). 3 s를 넘는 영역은 등분되어 같은 영역의 창끼리 표본 수가 1 이내로만 다르므로 frame 수 `1 + N//160`은 대부분 같다. 파일 전체의 frame 수는 101-301의 최대 201가지다. 학습 스크립트는 이미 같은 길이끼리 padding 없이 쌓는다.
- **제안**: 창별로 STFT와 fbank(top_db clip 포함)를 자기 길이로 따로 계산한다. frame 수가 같은 창의 `[1, F, n_mels]`를 쌓아 norm, ECAPA, classifier를 한 번에 돌리고(batch 상한 예: 16) 창 순서로 되돌린다. 표본 수가 아니라 frame 수로 묶는 것이 R63에서 논의되지 않은 부분이다.
- **기대 효과**: 100분 파일은 창 2-3천 x 14 ms = 28-42 s가 bucket당 batch(상한 16) 160-400회 x 15-20 ms = 3-8 s로 줄어 25-35 s 절감이라는 산식이 맞다(launch-bound라 batch당 host 시간이 거의 같다는 가정). quick meeting은 lid가 import 대기 구간 안이라 0-0.3 s이고, 창이 4-5개인 utterance set은 set당 1 s 안팎일 수 있다. 전부 실측이 필요하다. (분석가 원추정: forward 수가 L에서 frame 수 그룹 수로 준다. meeting은 다창 영역만 묶어도 수십 % 줄어든다(영역 길이 분포 측정 필요). 100분 파일은 창 2-3천 개가 최대 201개 bucket에 들어가 분당 약 0.3 s가 0.05 s 수준이 된다.; 근거 유형: 측정 필요)
- **무손실 근거**: 행 사이의 수학적 결합은 없지만(BN eval, reflect padding과 통계가 행별) batch 크기가 바뀌면 cuDNN, cuBLAS, reduce kernel의 선택과 합산 순서가 달라질 수 있다(1.4절). `conf >= min_confidence`(0.8), argmax, `_POSTERIOR_FLOOR`(1e-3), router의 임계가 뒤집힐 수 있다.
- **잃을 수 있는 것**: confidence가 마지막 자릿수에서 달라지면 R31의 기준으로 inexact다. batch의 activation 메모리가 B배가 된다(16 × `[9216, 301]` 약 177 MB).
- **검증 방법**: MSI에서 B=1 대 B=k의 행별 `torch.equal` 개수를 센다(opt-wbatch 방식). 전부 같으면 E1로 채택하고, 아니면 A/B 규칙(6개 항목의 출력과 WER)으로만 채택한다.
- **선행 기록**: R63(동일 길이 무padding batch는 미논의), open lead 11 (검증: 기각 이력 있으나 새 각도)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 가능 · 판정 조건부(E3). 코드 사실은 맞다: _windows는 영역을 등분하고(창 1.5-3 s), frame 수는 101-301의 201가지이며, ecapa_embed.py:188-199는 같은 표본 길이끼리 padding 없이 쌓는다(frame 수가 아니라 표본 수 기준). E3라는 finding의 자기 분류가 옳다: R87(Whisper encoder batch는 0행 bit-exact)과 R47(Silero batch의 마지막 비트 차이)로 보아 batch 크기가 바뀌면 cuDNN / cuBLAS 결과가 달라질 가능성이 높다. 그러면 confidence와 posterior 수치가 바뀌고 conf >= 0.8, _POSTERIOR_FLOOR, min_dwell 판정이 뒤집혀 STT routing과 transcript까지 달라질 수 있어 규칙 (1)에 걸린다. 따라서 MSI에서 B=1 대 B=k의 행별 torch.equal이 모든 frame 수와 batch 크기에서 전부 같을 때만 E1로 채택하고, 하나라도 다르면 A/B 규칙으로도 출력 수치가 바뀌므로 넣지 않는 것이 no-loss 원칙에 맞다. batch 상한 16은 ASP에서 177 MB x 2(reflect 복사 포함) + 약 180 MB의 일시 CUDA를 만들므로 상한을 4-8로 낮추고 ECA-05를 먼저 넣는다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 조건부(E3) · 손실 가능. 독립 추정: 창당 14 ms(316 launch) 가운데 창별로 남는 feature 몫은 약 16 launch = 약 1 ms이고, 나머지 약 13 ms가 batch당 한 번이 된다. 다만 ECAPA(C=1024, MFA 3072x3072) 한 행이 약 11 GFLOP이라 GPU 몫을 행당 약 3 ms로 보면(추정, 확인 불가) B=16 batch는 launch가 아니라 GPU에 묶여 45-60 ms가 된다. 100분 파일: 창 약 1,850개(발화 80 %, 창 평균 2.6 s) x 14 ms = 26 s가 feature 1.9 s + GPU 바닥 약 5.2 s + batch 약 240회의 launch 여분 1.5-3 s = 9-11 s로 줄어 절감 13-18 s이며, 1차 검증의 25-35 s보다 작다. 상한 4로도 batch 약 610회 x 13 ms + 1.9 s = 약 10 s라 이득의 약 85 %가 남는다. quick meeting: 103창 1.44 s가 pyannote import 대기(main이 약 4 s 기다린다) 안에 있어 wall 0-0.4 s다. utterance set 4개: set당 창 약 120개의 forward가 40회 안팎으로 줄어 set당 0.3-0.8 s, 합 1-3 s(307 s의 1 % 이하)다. 전부 실측이 필요하다. 가장 강한 반론은 R31의 선례다: confidence가 5번째 자리에서 움직인 것만으로 inexact로 처리했고, `language.segments[].confidence`와 `primary_confidence`는 반올림 없는 평균이라 마지막 비트 차이도 JSON에 그대로 나오며 0.8 임계, `_POSTERIOR_FLOOR`, router 판정이 뒤집힐 수 있다. 이 port의 `InputNormalization`(ecapa.py:683-702)과 SE, ASP의 mask 합은 SpeechBrain의 행별 loop가 아니라 batch 차원 reduce라서 conv와 `nn.Linear`(B=1과 B>1의 cuBLAS 경로) 말고도 달라질 수 있는 kernel이 더 있다; norm은 창별로 두어 위험 면적을 줄여야 한다. 채택 조건은 MSI에서 frame 수 101-301 전부 x 쓰는 batch 크기 전부 x 행 위치 전부의 `torch.equal`이 TF32 off 상태에서 100 %인 것뿐이고, 하나라도 다르면 A/B로는 수치 동일을 증명할 수 없으니 버린다. 그 증명은 그 GPU와 cuDNN build에만 유효하므로 CUDA에서만 켜고 CPU와 model-free는 B=1로 둔다(R47의 oneDNN 선례). 메모리: B=16의 일시 CUDA는 내 추정으로 0.6-0.8 GB이고, analyze에서는 뒤따르는 pyannote의 reserved 약 2 GB(3.5절 표의 2092 MB)에 묻히지만 run_asr에서는 VAD 동안 STT model이 preload되어 겹치면 `cuda_peak_alloc_mb`가 +5 %를 넘을 수 있으므로(확인 불가) 상한을 4로 하고 reserved와 shared memory까지 본다. library internal은 필요 없고(자체 port만 고친다) 기존 최적화(ahead 실행, TF32 off context, dtype lock)와 충돌하지 않는다.

### 6.6.6 기각 · 중복



- ECA-03 · 언어 ID 분류기(약 85 MB CUDA)를 단계가 끝나면 놓아 STT의 peak CUDA에서 뺀다 → **LME-06**에 병합(같은 변경).
- LGP-12 · ECAPA forward(LID, accent)가 `torch.no_grad`만 쓴다: `inference_mode`로 감싼다 → **ECA-17**에 병합(같은 변경).

## 6.7 STT 라우팅 스테이지 (stt.py)

### 6.7.1 알고리즘 분석

**[STB] STT 라우팅: 모델 호출 외의 CPU·데이터 측면**

**STB: stt.py의 모델 호출 밖 경로**

**비용의 위치.** 회의(5분) 계측에서 `Stt.__call__` 53.15 s는 감지 10.71 + 경로 38.75 + 정렬 3.68 s로 거의 다 설명된다(release 0.92 s는 그 안에 든다). 데이터 측 Python은 timer 해상도 아래다(정적 추정 수십 ms, 측정 필요). 이 단위의 실질 기여는 (1) 데이터 측 판단이 만드는 모델 load와 호출 수, (2) 긴 파일에서 드러나는 초선형 항, (3) 결정성과 정합성이다.

**오디오.** ingest가 `TARGET_SR`(16 kHz로 가정, base.py:106 기본값) float32 mono를 주므로 `_to_stt_rate`(2260-2265)는 복사 없는 `np.asarray`이고 `_clip`(2238-2241)은 view다. 재표본화는 일어나지 않는다. 샘플 복사는 모델 쪽 `Whisper._encode`(호출당 최대 1.92 MB)와 `_features_ahead`에서만 생긴다.

**`plan_chunks`(1467-1536), run당 1회.** VAD 구간을 `union_spans`로 합치고 30 s 초과분을 `_quietest_time`(20 ms frame 에너지의 argmin, float64 임시 배열 최대 15 s)으로 자른다. 조각 P개마다 `span_language`(span Ls개 전수), `piece_posterior`(bisect와 겹치는 창), `_speaker_at`(diar D개 전수)를 부른다. `_inherit_posteriors`는 근거 없는 조각 Pu마다 근거 있는 조각 Pk를 전수 비교한다. 시간은 O(P·D + P·Ls + Pu·Pk + L), 메모리는 O(P)다. 탐욕 병합은 O(P·언어 수)다.

**`_detect_unknown`(871-989), 1회.** 근거 없는 청크와 검사 대상 청크 C_d개마다 clip view 둘, 모델 감지 1회, 약 100개 언어 순위를 posterior로 접는 loop를 돈다. O(C_d·100)이다. `coalesce_chunks`(1545-1581)의 이웃 병합은 O(C)다.

**`_run_routes`(574-664), 1회.** 경로별 queue에 job을 넣고 모델을 하나씩 돈다. 데이터 측은 O(C + 텍스트 길이)다. `_redecode_sparse`는 언어별 rate의 `np.median`과 청크별 `sparse_holes`(구간 수 × 청크 단어 수, 30 s로 유계)를 계산한다. `_chunk_rate`는 청크마다 두 번 계산된다.

**`_align_untimed`(1150-1210), 1회.** untimed 세그먼트(청크당 1개)마다 정렬 1회를 한다. `words_from_alignment`가 단어마다 정규식을 compile하고, `carry_confidence`(two-pointer)와 `split_timed_segment`(→ `sentence_ends`)는 O(W)다. 정렬기는 대상 언어가 하나도 없어도 load된다.

**라벨과 span.** `_check_labels`는 run당 2회 돌고, 매번 `Lexicons`를 새로 만들어 stopwords.json을 읽은 뒤 세그먼트마다 6개 언어 집합을 조회한다. O(N·단어 수)다. `relabel_spans`는 span마다 전 세그먼트를 훑어 O(Ls·N + W)다. `minority_runs`는 O(N)이다.

**숫자(text/numbers.py).** digit 경로와 DiCoW 결과에서만 돈다. `whisper_digits`가 같은 token 열에 `alpha2digit`와 `difflib`을 두 번 돌린다. `ja_digit_groups`는 span 수 × token 수다. 모두 청크 길이로 유계다.

**thread와 lock.** `prefetch`의 thread는 `FRONT_LOADS` 아래에서 import만 한다. 다음 clip의 feature는 감지 호출 안에서 호출 thread가 만든다. `_Pass`는 호출 하나에 속하고 stage 자체에는 lock이 없다. 호출 동안 살아남는 데이터는 `state.encodings`(최대 32개, 개당 최대 5.76 MB)와 `state.suspects`(예외가 아니라 세그먼트)다.

**config.** stt 절의 모든 field를 확인했다. 출력을 바꾸지 않으면서 시간을 쓰는 기본값은 찾지 못했다. `word_timestamps`의 DTW 단어는 hole 검사, confidence, fallback에 쓰이고 timing pass는 eager에서 score pass와 합쳐져 있다(stt_models.py:1650-1656).

**초선형 항.** P·D, Pu·Pk, P·Ls, Ls·N 넷이다. 나머지는 C, N, W에 선형이다. 5분 회의에서는 모두 ms 단위이고 quick suite에는 보이지 않는다.

**[STA] STT 라우팅: 제어 흐름과 모델 호출 회계**

**STA: stt.py의 제어 흐름과 모델 호출 계산**

**호출 그래프.** `Stt.__call__`(510-570)은 `plan_chunks` → `_detect_unknown` → `coalesce_chunks` → `_run_routes` → `_keep_repeated` → `_align_untimed` → `_check_labels` → `_redecode_minority` → `_relabel_spans` → 보고 순으로 실행마다 한 번씩 돈다. backend none은 512-516행에서 바로 빠지므로 model-free 프로파일은 이 파일의 나머지를 전혀 보지 못한다.

**plan_chunks (1467-1536).** VAD 영역을 P개 piece로 자르고 piece마다 `span_language` O(Sp), `piece_posterior`(bisect 뒤 `windows[k:]` 슬라이스 복사 O(L)), `_speaker_at` O(D)를 부른다. `_inherit_posteriors`는 자기 창이 없는 piece마다 `known` 전체를 훑는다. 합계 O(P·D + P·L + P·Sp + P_unk·P_known)이고 모델 호출은 없다.

**_detect_unknown (871-989).** Whisper를 1회 load하고 `unknown`과 `check`의 chunk마다 `detect_language`를 1회 부른다(30 s로 패딩한 encoder 1회 + decoder 1 step). 호출 수는 C_det = |unknown| + |check|이다(회의 35회 × 251 ms). 결과는 span 언어 채택, span_doubt, catch-all 결합, 버림(980행) 중 하나를 정한다. 버림 분기도 `heard`를 봐야 정해지므로 미리 가지치기할 수 있는 호출은 없다. 검출기와 같은 가중치로 가는 chunk의 encoding은 최대 32개(3.8 MB씩) host에 보관된다.

**_run_routes (574-664).** route 순서대로 모델을 하나씩 올린다. load 수는 검출 Whisper 1 + (첫 route가 Whisper가 아니면 Whisper 재load 1) + Granite 1 + Qwen3-ASR 1 + aligner 1 + (소수 언어 run이 있으면 Whisper 1)이고 release 수도 같다. Whisper chunk 하나는 veto용 `detect_language` 0-1회(encoder는 decode와 공유), `transcribe` 1회(ValueError면 1회 더), 대안 언어가 있으면 `transcribe` 1회 더이다. `transcribe` 하나는 `decode_with_fallback`의 최대 6회 시도 × (generate + `_score`)이다. speech LLM route는 ceil(C_r/12)회의 `transcribe_many`와 남는 1개의 `transcribe`이다. `_redecode_sparse`(721-800)는 route의 chunk를 모두 디코드한 뒤 성긴 chunk마다 part 수만큼 다시 디코드하고, `m < need`이면 그 결과를 버린다.

**_align_untimed (1150-1210).** aligner를 1회 load하고 untimed segment(LLM chunk, aligner 언어의 Whisper chunk, part)마다 `align`을 1회 부른다. 호출 수 O(N_u), 호출당 고정 79-108 ms [R122].

**후처리.** `_check_labels`는 실행마다 2회 `Lexicons`를 새로 만들어 stopwords.json을 다시 읽고, segment마다 O(단어 수 × 6)이다. `_relabel_spans`는 span마다 모든 segment를 훑어 O(Sp·N + W)이다. `minority_runs`는 O(N)이다.

**비용 집중.** 회의 53.15 s 중 검출 10.71 s, route 38.75 s, 정렬 3.68 s, release 0.92 s이다. route 안에서는 Granite의 한 batch 11.95 s와 Whisper의 대안 언어 decode 한 번 9.14 s가 가장 크다. 대안 언어 decode의 결과는 1048-1050행의 비교 `other.avg_logprob > out.avg_logprob`를 통해서만 쓰이고, 지면 통째로 버려진다.

**초선형 항.** `_speaker_at` P·D, `_inherit_posteriors` P_unk·P_known, `piece_posterior` 슬라이스 P·L, `_words_by_language` Sp·N. 모두 Python 루프이고 5분 회의에서는 ms 단위, 100분 회의에서는 초 단위로 추정된다(측정 필요).

**DiCoW와의 관계.** `speaker_stt`는 영어 first-pass에서 단어의 `text`와 `start_sec`(`_first_index`, `join_letters`, `borrow_format`), 언어별 단어 수(share 게이트, 415-417행), 비영어 segment의 구간(`foreign`), `_diarized`가 아닌 영어 segment 전체를 쓴다. 대체되는 영어 segment에서 쓰이지 않는 것은 단어 confidence, `avg_logprob`, `no_speech_prob`뿐이며 이들은 fallback 판정과 같은 pass의 부산물이다. 게이트가 first-pass의 언어 비율에 의존하고 casing 차용이 aligner의 시작 시각에 의존하므로, first-pass의 모델 호출 중 생략 가능하다고 증명되는 것은 없다.

**메모리.** 16 kHz float32 오디오(초당 64 KB), 보관 encoding 최대 122 MB, `_encode`의 clip 복사 1.9 MB이다. peak는 모델 load가 정한다.

### 6.7.2 후보 요약표

| ID | 제목 | 상태 | 영향 | 정확성 | 공수 | 우선순위 | 기대 효과 |
|---|---|---|---|---|---|---|---|
| STB-01 | 정렬기가 다루지 않는 언어만 남은 파일에서도 forced aligner를 load하고 release한다 (지연 load로 제거) | 채택 후보 | A | E0 | XS | P0 | Qwen3-ASR의 정렬기 비대상 언어(nl, ar, pl, tr 등 19개)만 남은 파일에서 load 1.38 s(R122)가 사라진다. release의 gc와 empty_cache를 그대로 두면 1.4 s, 함께 건너뛰면 약 1.5 s이고, co… |
| LGP-07 | cold run에서 다음 route 모델의 checkpoint를 GPU-bound 구간에 page cache로 미리 읽는다 | 채택 후보 | A | E0 | M | P0 | warm run은 0이다. cold run의 상한은 읽는 bytes / NVMe 속도 - bytes / page-cache 속도(4.47 GB/s, R24)이다. 약 17 GB를 2-3 GB/s로 읽는다고 가정하면 약 2-5 s이나, MSI의 NVM… |
| STA-03 | catch-all Whisper의 chunk를 idle 검출 Whisper로 먼저 디코드하고 수용은 제 차례로 미룬다 (sparse 재디코드가 불가능함이 증명될… | 채택 후보 | A | E1 | L | P1 | 해당 파일에서 Whisper 재load 1.06-1.36 s [R117] + release 약 0.15 s(0.92 s / 6회) = 약 1.2-1.5 s이다. quick meeting은 10 s 이상 catch-all chunk가 있어 0이다. q… |
| LGP-11 | release의 `empty_cache`를 다음 load의 processor 로드와 겹친다 | 채택 후보 | B | E0 | S | P1 | release 1회는 0.92/6 = 약 0.15 s이고, gc.collect 몫을 R42의 gen2 평균(0.72-0.88 s / 19회 = 약 0.04 s)으로 추정하면 empty_cache와 삭제 몫은 회당 최대 약 0.11 s다. 뒤에 pro… |
| STA-05 | 보관 encoding 32개의 한도가 coalesce로 사라질 chunk에도 쓰인다: 긴 파일에서 encoder 재실행이 남는다 | 채택 후보 | B | E1 | S | P1 | 되찾는 slot당 약 0.22 s이고 상한은 32개 × 0.22 ≈ 7 s다. 실제 값은 '32개가 찬 뒤에도 살아남는 chunk 수'와 'coalesce로 버려진 보관 수' 중 작은 쪽에 달려 있어 긴 파일의 실측 없이는 확인 불가다. quick … |
| STA-06 | 같은 Whisper를 한 실행에서 2-3번 올릴 때 processor를 매번 다시 만든다 | 채택 후보 | B | E1 | S | P1 | Whisper 재load당 최대 0.24 s다. 이 수치는 `_fastload` 이전의 cProfile 값이라(R26) plain timer로는 더 작을 수 있다. quick meeting은 재load 1회(1.22 s 안)이므로 약 0.1-0.24… |
| STB-03 | `plan_chunks`의 조각별 전수 스캔 셋(`_speaker_at` O(P·D), `_inherit_posteriors` O(Pu·Pk), `span_la… | 채택 후보 | B | E1 | S | P1 | `_speaker_at`만 100분 회의에서 P·D ≈ 5-12백만 회 × 0.3-0.4 µs ≈ 1.5-5 s이고 길이의 제곱으로 는다(P, D는 quick 회의의 추정치를 20배씩 늘린 가정이며 미측정). `_inherit_posteriors`는… |
| STB-04 | 감지 pass의 언어 순위를 `_Pass`에 보관해 같은 청크의 강제 언어 veto와 무강제 decode가 decoder step을 다시 돌리지 않게 한다 | 채택 후보 | B | E1 | S | P1 | 없어지는 것은 decoder 1 step, softmax, `.cpu()` 동기화로 호출당 약 15-30 ms다(251 ms − encoder 약 220 ms; 이 경로에서 feature는 이미 다시 만들지 않는다). 회의에서는 veto 2회와 무강… |
| STA-01 | 대안 언어 decode의 sampling 시도를 log-probability 상계로 조기 중단한다 (R116의 새 각도) | 채택 후보 | B | E1 | L | P2 | 측정 전에는 확인 불가다. 9.14 s 중 temperature 0의 beam 시도(약 17 ms/step)는 그대로 남고 sampling 5회만 대상이다. 속도 손실을 없애는 임계((room+1)·min(beat, -1.0) ≈ -444 nat)로… |
| LME-03 | 단계별 RSS/CUDA 장부를 만든다: 두 번째 모델을 쓰면 호스트 RAM이 약 1.3 GB 더해지는 원인이 미상이다 | 채택 후보 | C | E0 | S | P2 | 계측 자체의 이득은 0이다. ls_other의 초과분 약 1.3-1.4 GB(4003 대 2623 MB) 가운데 해제 가능한 몫이 있으면 그만큼 피크 RAM이 내려가지만 원인이 미상이라 추정할 수 없다. |
| STA-10 | `_check_labels`가 실행마다 두 번 `Lexicons`를 새로 만들어 stopwords.json을 다시 읽는다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 측정 필요(stopwords.json의 크기를 모른다). 파일 읽기와 JSON 파싱 한 번, 집합 6개 생성 한 번으로 ms 단위이다. |
| STA-11 | `piece_posterior`가 piece마다 `windows[k:]` 슬라이스를 복사한다: O(P·L) | 채택 후보(검증 미완) | C | E0 | XS | P2 | 100분 파일에서 P ≈ 3000, L ≈ 4000이면 참조 복사 약 600만 회로 약 0.02-0.05 s이다. quick 회의는 측정 불가 수준이다. |
| STA-12 | `_to_stt_rate`가 Stt와 SpeakerStt에서 각각 전체 파일에 실행된다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 측정 필요: `ctx.sample_rate`가 16000이면 0이다. 다른 rate이면 파일 길이에 비례하는 `resample_poly` 한 번이 없어진다. |
| STA-14 | MixedChunk 뒤의 `_decode_ahead`가 이미 디코드해 둔 chunk를 다시 디코드한다 (기본 설정에서는 실행되지 않는 경로) | 채택 후보(검증 미완) | C | E0 | XS | P2 | 기본 설정에서는 0이다. `stt.llm_batch`를 쓰는 구성에서는 MixedChunk 하나당 최대 size − 1개 chunk의 중복 디코드(chunk당 약 2 s [R111])가 없어진다. |
| STB-05 | 보관 encoding이 clip 샘플 복사본까지 들고 있다: 항목당 최대 5.76 MB (주석은 3.8 MB) | 채택 후보(검증 미완) | C | E0 | XS | P2 | 최대 61 MB다(32개 × 30 s). 회의에서는 보관 5개(R69)로 10 MB 이하다. 시간 변화는 없다. |
| STB-06 | `_find_item`이 정렬된 단어마다 정규식을 compile한다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 측정 필요다. cache miss마다 수십 µs의 compile이고, 100분 파일(단어 약 1.5만 개 가정)에서 0.1-0.5 s로 추정한다. 5분 회의에서는 수십 ms 이하다. |
| STB-09 | `state.suspects`가 `id(chunk)`를 key로 쓰는데 `split_borrowed`의 part는 도중에 해제될 수 있어 id가 재사용될 수 있다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 시간 이득은 없다. 드문 연쇄(MixedChunk 분할, suspect, 다른 route의 성공, 이후 또 다른 분할 part의 전 route 실패)에서 잘못된 텍스트가 중복 출력되는 것을 막는다. |
| STB-10 | `whisper_digits`가 같은 token 열에 `alpha2digit`와 `difflib`을 두 번 돌린다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 측정 필요다. transcript당 `alpha2digit` 1회와 `SequenceMatcher` 1회(30 s 청크에서 ms 이하로 추정)를 줄인다. 회의의 DiCoW 창 수는 32개 이하다. |
| STB-11 | `_check_labels`가 run마다 두 번 `Lexicons`를 새로 만들어 stopwords.json을 다시 읽고 6개 집합을 다시 만든다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 측정 필요다. run당 JSON parse 1-2회와 집합 구성(각 ms 수준으로 추정)을 줄인다. |
| STB-12 | `_chunk_rate`를 청크마다 두 번 계산한다 (sparse 검사 안과 직후의 rate 기록) | 채택 후보(검증 미완) | C | E0 | XS | P2 | 청크당 text 길이에 비례하는 연산 1회(µs 단위), 전체 O(총 문자 수)의 절반이다. 회의에서 1 ms 미만으로 추정한다. |
| STB-13 | `relabel_spans`가 span마다 전체 세그먼트를 훑는다 (O(Ls·N)) | 채택 후보(검증 미완) | C | E1 | XS | P2 | Ls = 50, N = 5,000이면 25만 회 반복(수십 ms)이 O(N + Ls·log N + W)로 준다. span이 1-3개인 보통 파일에서는 차이가 없다. |
| STB-14 | text/numbers.py의 호출별 재작업: 실패하는 import 재시도, `ja_digit_groups`의 span × token 탐색, 글자마다 `unic… | 채택 후보(검증 미완) | C | E0 | XS | P2 | transcript당 µs에서 수백 µs다. digit 경로(configs/finetuned.yaml)와 script 검사에서만 돌며 측정 필요다. |
| STB-15 | 세그먼트와 단어마다 반복되는 작은 재계산: `Route.label`의 dict 생성, `_whisper_segments`의 이중 `strip`과 이중 `t(w.… | 채택 후보(검증 미완) | C | E0 | XS | P2 | 단어당 약 0.3-0.5 µs, 세그먼트당 약 0.2 µs다. 회의 전체로 1 ms 미만이다. |
| STA-08 | 검출 때 얻은 언어 순위를 chunk별로 보관해 veto와 무언어 decode의 `_language_probs`를 다시 돌지 않는다 | 채택 후보(검증 미완) | C | E1 | S | P2 | 재사용 1회당 약 30 ms이다. quick 회의는 2회이므로 약 0.06 s이다(R69: 같은 clip의 forced-language check 2회). 언어 ID가 Whisper에 맡겨진 구성에서는 Whisper chunk 수 × 30 ms이다. |
| STA-15 | `_words_by_language`가 span마다 모든 segment를 훑는다: O(Sp·N) | 채택 후보(검증 미완) | C | E1 | S | P2 | 100분 파일에서 N ≈ 2000, Sp ≈ 50이면 약 10만 회 × 1 µs ≈ 0.1 s가 수 ms로 준다(가정). 단일 언어 파일(Sp가 한 자리)에서는 0에 가깝다. |
| STA-13 | `combine_opinions`의 합산 순서와 dict 순서가 문자열 hash seed에 의존한다 (결정성) | 채택 후보(검증 미완) | C | E2 | XS | P3 | 속도 이득은 없다. 경계에 걸린 chunk의 route가 실행마다 달라질 가능성(값 차이 1 ulp 수준이라 확률은 극히 낮다)을 없앤다. |
| STB-08 | `combine_opinions`와 `_geometric_pool`의 합산 순서와 dict 순서가 str hash 순서를 따른다 (process마다 다를 수 있… | 채택 후보(검증 미완) | C | E2 | XS | P3 | 시간 이득은 없다. 문턱(0.8 − 1e-9, 0.3, 0.5, 1e-3)의 knife-edge와 동률에서 run 간 차이가 날 가능성을 없앤다. |
| STB-07 | `_check_labels`와 `_redecode_minority`가 route를 label로 찾아, label이 같은 두 route(Whisper tier와 … | 채택 후보(검증 미완) | C | E3 | S | P3 | 시간 이득은 없다. `pipeline_info.stt_models[].languages`, `pipeline_info.stt`, `stt_model_used`의 집계가 바로잡힌다. |
| STA-09 | 버려지는 Whisper decode에도 단어 timing(median filter + DTW)을 계산한다 | 채택 후보(검증 미완) | C | E0 | M | P3 | 버려지는 decode 하나당 약 10-20 ms이다. quick 회의는 4-6회로 약 0.05-0.1 s이고, 대안 decode가 30회인 세션(R116)은 약 0.4-0.6 s이다. |
| LGP-06 | LGP-02로 생긴 여유에 Granite 4-row step을 넣는다 (E3, A/B 필수) | 조건부(E3) | A | E3 | S | X | 상한은 Granite batch 11.95 s x 6.4 %(R101 sweep 17.3 → 16.2 s) = 약 0.76 s이다. `_row_cap`은 byte 기준(stt_models.py:479-484)이라 30 s보다 짧은 chunk는 이미 … |
| LME-13 | 더 작은 모델로 넘어가는 전환에서 empty_cache가 필요한지 잰다: 해제 6회에 0.92 s | 기각 | C | E0 | S | - | 상한 0.3-0.45 s는 그대로 남는 gc.collect와, 없어지지 않고 load 뒤로 옮겨질 뿐인 empty_cache까지 센 값이다. 실제로 줄어드는 것은 재사용된 block의 cudaFree와 cudaMalloc뿐이고, 피크 규칙을 지킬 수… |
| LCP-08 | DiCoW load 를 aligner 의 alignment 구간 옆에서 미리 시작한다 (aligner 1750 + DiCoW 1543 MB 동시 상주) | 기각 | C | E1 | M | - | 상한은 DiCoW load 1.10 s 중 lock 밖의 가중치 읽기 부분이다. aligner 호출이 길이와 무관한 고정 비용(79-108 ms, R122)이라 GIL이나 launch에 묶여 있을 가능성이 높고 R142에서는 같은 식의 겹침이 시간만… |
| LGP-08 | 3 chunk를 위해 Qwen3-ASR을 올렸다 내린다: 작은 route를 이미 로드될 모델로 넘기는 임계 (E3) | 기각 | C | E3 | M | - | 절약분은 Qwen3-ASR load 1.87 + release 약 0.15 + decode 1.04 = 3.06 s이다. 대신 Whisper가 chunk 3개를 beam search로 decode해야 한다. 회의의 Whisper는 9.14 s짜리 한… |
| STA-02 | 검출용 Whisper의 load를 pyannote의 GPU 실행 동안 미리 한다 (필요가 증명될 때만) | 기각 | C | E3 | M | - | 0에 가깝다. pyannote 실행 창(3.76-3.81 s)은 이미 `stt-imports` thread의 transformers import(3.27 s + Whisper modeling 0.56 s, 6절 14번)가 차지하고, Whisper l… |
| LGP-04 | catch-all Whisper chunk를 idle detection Whisper로 먼저 decode하고 sparse 판정과 accept만 route 차례로… | 중복 | A | E1 | L | - | 조건이 맞는 파일에서 Whisper 재load 1.06-1.36 s + release 약 0.15 s = 약 1.2-1.5 s이다. quick meeting은 적힌 대로 구현하면 0이 아니라 약간 손해다. sparse 재디코드 때문에 재load가 남… |
| STB-02 | catch-all Whisper 청크를 감지 직후 idle Whisper로 먼저 decode하고 sparse 검사만 제자리로 미룬다 (R115의 새 각도: 두 … | 중복 | A | E1 | L | - | flag와 pass-on이 없는 파일에서 Whisper 재load 1.06-1.36 s + release 약 0.15 s = 약 1.2-1.5 s이다. flag가 있는 파일(quick meeting, Whisper sparse 재decode 1.52… |
| STA-04 | `_speaker_at`이 piece마다 diarization segment 전체를 훑는다: O(P·D) | 중복 | B | E1 | S | - | 100분 회의에서 약 1.5-5 s가 수십 ms로 준다(P·D 5-12백만 회 × 0.3-0.4 µs; P, D는 가정이며 미측정). quick 회의는 약 0.01 s다. |
| STA-07 | `_inherit_posteriors`가 창 없는 piece마다 `known` 전체를 훑는다: O(P_unk·P_known) | 중복 | B | E1 | S | - | 자기 창이 없는 piece의 비율을 모르므로 확인 불가다. 100분 회의에서 P ≈ 1,600-3,000의 30-40 %가 그렇다면 0.5-2백만 회 × 0.1-0.4 µs ≈ 0.05-0.6 s이고 quick 회의는 수 ms다. |

상태별: 채택 후보 10, 채택 후보(검증 미완) 19, 조건부(E3) 1, 기각 4, 중복 4 (합계 38)

### 6.7.3 채택 후보 상세 (영향 S · A · B)

#### STB-01 · 정렬기가 다루지 않는 언어만 남은 파일에서도 forced aligner를 load하고 release한다 (지연 load로 제거)
- **등급**: 영향 A · 정확성 E0 · 공수 XS · 우선순위 P0 · 분류 model-lifecycle · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:802-816,1158-1210,2356-2361; src/audioanalizer/pipeline/stages/stt_models.py:59-70; src/audioanalizer/config.py:91-97`
- **현재 동작**: `_align_untimed`는 `state.untimed`가 비어 있지 않고 `cfg.aligner != "none"`이면 loop 전에 무조건 `M.QwenAligner.load`를 부른다(1163-1171). 사용 조건은 `seg.language in M.ALIGNER_LANGUAGES`(1179)이고 이 집합은 zh en yue fr de it ja ko pt ru es 11개뿐이다. Qwen3-ASR의 그 밖 언어(`_QWEN_NAMES`의 ar, cs, da, nl, fil, fi, el, hi, hu, id 등)로만 된 파일은 load 1.38 s(R122)와 `gc.collect()` + `empty_cache`(1198-1202)를 치르고 한 번도 정렬하지 않는다. Whisper 세그먼트는 `_retime_whisper`(2356-2361)가 같은 집합을 요구하므로 untimed에 들어오면 항상 정렬기를 쓴다.
- **제안**: `_check_labels`(1160-1161) 뒤에 `need = any(seg.language in M.ALIGNER_LANGUAGES for seg in state.untimed)`를 계산한다. False면 load 블록과 release 블록(1198-1202)을 건너뛰고 `loaded`를 True로 취급해 STT_NO_WORD_TIMINGS 문구("does not cover or could not align them")를 지금과 같게 둔다. `cfg.aligner == "none"`의 reason은 그대로 둔다. release 블록은 aligner key가 `self._models`에 실제로 있을 때만 실행한다.
- **기대 효과**: Qwen3-ASR의 정렬기 비대상 언어(nl, ar, pl, tr 등 19개)만 남은 파일에서 load 1.38 s(R122)가 사라진다. release의 gc와 empty_cache를 그대로 두면 1.4 s, 함께 건너뛰면 약 1.5 s이고, cold run과 CPU-only에서는 1.9 GB 읽기만큼 더 크다. quick suite 6개 항목은 0 s다. (분석가 원추정: 해당 파일당 load 1.38 s + release 약 0.15 s(0.92 s / 6회) ≈ 1.5 s다. quick suite 6개 항목은 모두 정렬기 언어(en, ja, ko, de)라 0 s다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 정렬기를 쓰는 세그먼트가 하나도 없는 경우에만 load를 생략하므로 모델 결과가 출력에 들어가지 않는다. 정렬기가 정상 load되는 설치에서는 segments와 warnings가 문자 단위로 같다.
- **잃을 수 있는 것**: 정렬기 load가 실패하는 설치에서 이 경우의 warning 문구가 "unavailable (...)"에서 "does not cover ..."로 바뀐다(세그먼트와 수치는 같다). peak CUDA와 RAM은 줄기만 한다.
- **검증 방법**: test_stt_router 방식의 fake로 untimed가 전부 비대상 언어일 때 `QwenAligner.load` 호출 0회와 기존과 같은 segments, warnings를 확인한다. 대상 언어가 하나라도 있으면 호출 1회와 동일 출력을 확인한다. MSI에서 네덜란드어나 아랍어 FLEURS 묶음의 `_align_untimed` timer를 본다.
- **선행 기록**: R119, R122 (load 1.381 s의 출처). 지연 load 자체는 registry에 없다. (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 가능 · 판정 가드 조건부 유지. `_accept`(stt.py:812)가 speech-LLM segment를 언어와 무관하게 `state.untimed`에 넣고 기본 tier(config.py:95)가 Qwen3-ASR에 그 30개 언어를 모두 보내므로, 헛 load는 실제로 일어난다. 정렬기 결과가 출력에 들어가지 않는 경우에만 생략하므로 정상 설치에서는 segments와 warnings가 같다. 유일한 출력 차이는 정렬기 load가 실패하는 설치에서 STT_NO_WORD_TIMINGS의 사유가 'unavailable (...)'에서 'does not cover ...'로 바뀌는 것이며, 어떤 guard로도 없앨 수 없으므로 소유자가 받아들일지 정해야 한다. guard: `need`는 1160-1161의 `_check_labels` 뒤에 계산한다. gc.collect와 empty_cache는 그대로 두는 편이 안전하다(앞 route가 남긴 cache 반환을 건너뛰면 뒤 단계의 CUDA 예약량이 달라질 수 있다). 동치 테스트는 fake로 비대상 언어만일 때 `QwenAligner.load` 0회, 대상 언어가 하나라도 있으면 1회, 그리고 segments와 warnings 동일을 확인한다.
- **2차 의견(손실 사냥·레드팀)**: 성립 · 가드 조건부 허용 · 손실 가능. 독립 추정: 해당 파일당 1.38 s다. `_align_untimed` 3.68 s = load 1.38 + 정렬 21회 2.08 + 나머지 0.22이고 이 가운데 load만 사라진다(R122의 1.381 s). release의 gc와 empty_cache(0.92 s / 6회 = 약 0.15 s)는 E0를 지키려면 남겨야 하므로 세지 않는다. quick suite 6개 항목은 en, ja, ko, de라 0 s다. CPU-only와 cold run에서는 1.9 GB 읽기만큼 더 크지만 미측정이다. 피크 CUDA는 변하지 않는다(정렬기 단독 1750 MB는 피크가 아니다). 사실과 E0 논거는 코드와 맞는다. speech-LLM segment는 언어와 무관하게 `state.untimed`에 들어가고(stt.py:812), Whisper segment는 `_retime_whisper`(2356-2361)가 같은 집합을 요구하므로 `need`가 False인 경우는 Qwen3-ASR의 비대상 19개 언어만 남은 파일뿐이다. 손실 시나리오는 둘이다. (1) 정렬기 load가 실패하는 설치에서 그런 파일의 STT_NO_WORD_TIMINGS 사유가 'unavailable (...)'에서 'does not cover ...'로 바뀌어 설치 결함의 단서가 그 파일에서 사라진다. guard로 없앨 수 없으므로 소유자 승인이 필요하다. 반대로 `_LOAD_ERRORS` 밖의 예외(load 중 CUDA OOM 등)로 STT 단계 전체가 실패하던 경우는 없어지므로 이쪽은 개선이다. (2) `unload_between_tiers`가 꺼진 세션에서는 load가 없어지지 않고 다음 대상 언어 파일로 옮겨져 그 item이 약 1.4 s 늦게 보인다(합은 같다). guard: `need`는 1160-1161의 `_check_labels` 뒤에 계산한다(label이 바뀔 수 있다). 1198-1202의 `gc.collect`와 `empty_cache`는 그대로 실행한다(건너뛰면 뒤 단계의 CUDA 예약량과 수거 시점이 달라져 E0 논거가 약해지고, 차이는 0.15 s뿐이다). 테스트는 fake로 비대상 언어만일 때 load 0회, 대상이 하나라도 있으면 1회, segments와 warnings 동일, `FakeAligner.fail`일 때의 문구를 고정한다. 정렬기 load는 직렬 구간이라 채택된 overlap에 가려진 시간이 아니며 충돌도 없다.

#### LGP-07 · cold run에서 다음 route 모델의 checkpoint를 GPU-bound 구간에 page cache로 미리 읽는다
- **등급**: 영향 A · 정확성 E0 · 공수 M · 우선순위 P0 · 분류 io · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:586-597; src/audioanalizer/pipeline/stages/stt_models.py:135-148; src/audioanalizer/_fastload.py:283-320`
- **현재 동작**: 각 checkpoint(Whisper 3.09 GB, Granite 5.04 GB, Qwen3-ASR 4.08 GB, aligner, DiCoW)는 load 시점에 처음 읽힌다. warm에서는 readinto가 2.87 GiB에 0.69 s다. 부팅 뒤 첫 실행에서는 NVMe 읽기가 load 안에서 직렬로 일어난다(R16: cold Whisper 9.06 s 대 3.42 s). `_fastload` 이후의 cold 수치는 registry에 없다.
- **제안**: `_run_routes`가 route를 고른 시점에 그 다음 route 모델의 safetensors 파일을 thread가 16 MiB씩 `readinto`로 한 번 훑는다(버퍼 1개 재사용, CUDA 미사용). 처음 64 MiB의 처리율이 page-cache 수준(임계는 측정으로 정함)이면 이미 warm으로 보고 중단한다. 첫 모델(detection Whisper)은 `Stt.prefetch`의 thread에서 import 뒤에 같은 일을 한다.
- **기대 효과**: warm run은 0이다. cold run의 상한은 읽는 bytes / NVMe 속도 - bytes / page-cache 속도(4.47 GB/s, R24)이다. 약 17 GB를 2-3 GB/s로 읽는다고 가정하면 약 2-5 s이나, MSI의 NVMe 속도와 재부팅 뒤 수치가 없어 미측정이다. (분석가 원추정: cold run에서 모델당 '파일 크기 / NVMe 속도 - 파일 크기 / page-cache 속도'만큼이며 합계 약 16 GB에서 수 초로 추정한다(측정 필요). warm run의 이득은 0이다.; 근거 유형: 측정 필요)
- **무손실 근거**: 파일 내용을 OS cache에 올릴 뿐이고 load가 읽는 bytes는 같다.
- **잃을 수 있는 것**: warm run에 판별용 64 MiB 읽기가 모델당 십수 ms 추가된다. 판별이 틀리면 수 GB memcpy가 메모리 대역을 쓴다(R136). RAM이 작은 기기에서는 page cache가 다른 것을 밀어낸다. 프로세스 working set은 늘지 않는다.
- **검증 방법**: 재부팅 직후 fresh CLI로 meeting wall을 유무 비교한다. warm 3회로 느려지지 않음을 확인하고 출력 동일을 본다.
- **선행 기록**: R16, R24 (page cache에 있는 warm 조건의 실험만 있음) (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. R16의 9.06 s (cold)는 `_fastload` 이전의 process 첫 load다. R26이 말하는 first-load-in-process 비용(약 3 s)이 섞여 있어 disk cold의 근거로는 약하다. Whisper 2.87 GiB는 R24로 확인되나 Granite와 Qwen의 파일 크기는 확인 불가다. 출력은 구성상 같다. 손실 가능성은 속도 쪽이다. 64 MiB 처리율 판별이 빠른 NVMe와 page cache를 가르지 못하면 warm run에서 수 GB memcpy가 메모리 대역을 쓴다(R136). 예측 읽기가 끝나기 전에 load가 시작되면 같은 파일을 두 번 읽는다. 재부팅 직후에는 torch DLL 읽기와 disk를 다툰다. guard는 처리율 추정 대신 부팅당 1회 stamp를 쓰고, load 시작 시 읽기를 중단하며, 경로를 HF cache에서 offline으로만 찾고, 실패를 무시하고, model-free에서는 no-op으로 두는 것이다. 먼저 재부팅 직후 fresh CLI의 load별 시간을 warm과 비교해 cold 초과분이 실제로 있는지 잰다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 가능. 독립 추정: warm run은 0이고 quick suite A/B에는 나타나지 않는다. cold run의 상한은 bytes x (1 / v_disk - 1 / 4.47 GB/s)다. checkpoint 합계 약 17.3 GB(Whisper 3.1 + Granite 5.1 + Qwen3-ASR 4.1 + aligner 1.9 + DiCoW 약 3.1, DiCoW 크기는 추정)에서 v_disk가 3 GB/s면 1.9 s, 2 GB/s면 4.8 s, 4.5 GB/s 이상이면 0 s다. 부팅 뒤 첫 실행에만 해당하고 MSI의 NVMe 속도가 없어 미측정이다. 출력은 E0다. `_fastload._read`는 `open(path, "rb", buffering=0)`과 `readinto`를 쓰므로(_fastload.py:298-312) OS cache를 거치고, 미리 채운 page cache를 load가 그대로 쓴다. 손실은 속도 쪽에 구체적으로 있다. (1) 제안대로 route를 고른 시점에 읽기 시작하면 현재 route의 cold load와 같은 NVMe를 나눠 쓴다. 2.5 GB/s 가정에서 Granite 5.1 GB의 읽기가 2.0 s에서 약 3.7 s로 늘고 Qwen에서 되찾는 것은 0.7 s뿐이라 cold run이 오히려 약 1 s 느려진다. 읽기는 현재 모델의 load가 끝난 뒤(decode 구간)에만 시작해야 한다. (2) 64 MiB 처리율 판별은 성립하지 않는다. R24의 4.47 GB/s는 4 thread 값이고 1 thread의 page-cache 복사 속도는 NVMe 순차 읽기 속도와 겹친다. warm run에서 오판하면 약 17 GB memcpy가 prosody child와 features thread의 메모리 대역을 빼앗는다. 부팅당 1회 stamp로 바꿔야 하며, Windows의 Fast Startup에서는 uptime이 초기화되지 않아 stamp가 warm으로 남을 수 있다(이득만 없고 손실은 없다). (3) 첫 모델의 읽기는 cold 시작에서 torch / CUDA DLL 읽기와 disk를 다투므로 front가 느려지지 않는지 재야 한다. 근거 수치도 약하다. R16의 9.06 s (cold)에는 process 첫 load 비용 약 3 s(R26)가 섞여 있고, `_fastload` 뒤의 cold 수치와 MSI의 NVMe 속도, RAM 크기는 registry에 없다(확인 불가). 재부팅 직후 fresh CLI에서 load별 cold 초과분이 있음을 먼저 잰 뒤에만 진행한다. 읽기 thread는 load 시작 시 중단하고, offline 경로만 쓰며, 실패를 무시하고, model-free와 CPU-only에서는 no-op으로 둔다.

#### STA-03 · catch-all Whisper의 chunk를 idle 검출 Whisper로 먼저 디코드하고 수용은 제 차례로 미룬다 (sparse 재디코드가 불가능함이 증명될 때만)
- **등급**: 영향 A · 정확성 E1 · 공수 L · 우선순위 P1 · 분류 model-lifecycle · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:586-597,648-663,767-770,854-857,993-1084`
- **현재 동작**: 첫 route가 Whisper가 아니면 596행에서 idle Whisper를 release하고, speech LLM들이 끝난 뒤 catch-all route를 위해 같은 가중치를 다시 올린다(1.06-1.36 s [R117]). R115는 catch-all을 먼저 돌리는 안을 'sparse 검사의 기준(`state.rates`)이 바뀐다'는 이유로 기각했다.
- **제안**: 조건: `self._idle`이 catch-all과 같은 모델이고, catch-all보다 앞선 pending route가 모두 granite/qwen이며, catch-all job의 chunk가 모두 `_SPARSE_MIN_CHUNK_SEC`(10 s) 미만이다(769행에서 반드시 `continue`). 그러면 release 전에 catch-all job마다 `_decode`를 실행하고 결과 또는 예외의 내용(SuspectTranscript의 segments, ratio, truncated, 문자열)과 `ctx.warn` 호출을 버퍼에 담는다. catch-all의 원래 차례에는 버퍼를 job 순서대로 재생하여 오늘의 629-657행(경고, `_pass_on`, `_redecode_sparse`, `_accept`, `state.rates`)을 그대로 수행한다. 그사이 다른 route에서 넘어온 job이 있을 때만 Whisper를 올린다.
- **기대 효과**: 해당 파일에서 Whisper 재load 1.06-1.36 s [R117] + release 약 0.15 s(0.92 s / 6회) = 약 1.2-1.5 s이다. quick meeting은 10 s 이상 catch-all chunk가 있어 0이다. quick suite에서 해당하는 item이 있는지는 미측정이다. (분석가 원추정: 해당 파일에서 Whisper load 1회(1.06-1.36 s)와 release 1회(0.92 s / 6 ≈ 0.15 s)가 없어진다. quick 회의는 10 s 이상의 catch-all chunk가 있어(sparse 재디코드 1.52 s가 실제로 돌았다) 해당하지 않고 변화가 없다. 얼마나 많은 파일이 해당하는지는 측정이 필요하다.; 근거 유형: 측정 필요)
- **무손실 근거**: 디코드는 같은 가중치의 다른 시점 실행이다(R68과 같은 논거). `state.used`, `state.untimed`, `state.rates`, 경고의 순서는 재생 단계가 원래 위치에서 만들므로 그대로이다. granite/qwen route는 `state.detections`, `state.detector`, `state.encodings`를 건드리지 않는다. 10 s 미만 chunk는 `_redecode_sparse`가 모델을 부르지 않는다.
- **잃을 수 있는 것**: 조건을 넓혀 10 s 이상 chunk까지 먼저 디코드하면, sparse 재디코드가 필요할 때 재load에 더해 CUDA graph capture가 한 번 더 들어 그 파일이 느려진다. 그래서 증명 가능한 조건으로만 제한한다. 예외 객체를 보관하면 traceback이 모델을 붙잡으므로(442-444행 주석) 내용만 보관해야 한다. 오늘 두 번째 load가 실패하던 상황에서는 결과가 달라진다(더 나은 쪽이다).
- **검증 방법**: router 테스트(fake 모델): 조건이 참인 계획에서 segment, 경고 순서, `pipeline_info.stt_models`가 오늘과 같고 Whisper가 1회만 만들어짐을 확인한다. 조건이 거짓이면 호출 순서가 오늘과 같음을 확인한다. 항목별 catch-all chunk 길이 분포를 기록해 적용 빈도를 잰 뒤 A/B한다.
- **선행 기록**: R115 (기각), R117 (열린 항목 6), R68, R69. 다른 점: 디코드만 앞당기고 sparse 검사, 수용, rate 기록은 원래 차례에 한다. 그 검사가 모델을 부를 수 없음이 증명될 때만 적용한다. (검증: 기각 이력 있으나 새 각도)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 사실 진술은 모두 코드와 맞는다. 596행에서 release하고, 769행의 `continue`는 `sparse_holes`와 `_whisper_parts`(780)보다 앞이며, `_llm_chunk`는 state를 받지 않는다. sampling은 호출마다 seed를 고정하므로(stt_models.py:1135-1145) 호출 시점의 영향이 없다. `ctx.warn`은 단순 append(base.py:165-166)라 재생이 정확하다. guard는 다음과 같다. `cfg.unload_between_tiers`가 켜져 있고 idle과 같은 모델일 때만 적용한다. 앞선 pending route가 모두 granite/qwen이어야 한다. 예외 객체 대신 내용만 보관한다. pass-on job이 생기면 재load하되, 이때 graph capture가 한 번 더 드는 비용을 잰다. Whisper graph가 공유 pool에 Granite보다 먼저 잡히므로 item별 피크 CUDA가 오르지 않음을 확인한다(headroom 90-171 MB). 등가 테스트는 test_stt_router의 fake로 segments, warnings 순서, `pipeline_info.stt_models`, load 횟수를 비교한다. MSI에서는 검출 instance의 decode가 새 instance의 decode와 같은지(R68과 같은 가정) 확인한다. 가장 큰 반론은 적용 빈도다. catch-all chunk 길이 분포와 두 번째 Whisper load의 원인(catch-all인지 minority redecode인지)을 먼저 기록해야 한다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 가능. 독립 추정: 해당 파일당 Whisper 재load 1회 1.06-1.22 s(run 안의 plain timer, budget의 route load 1.22 s) + `_release` 1회 약 0.15 s(0.92 s / 6회) = 약 1.2-1.4 s다. 앞선 route가 chunk를 catch-all로 넘긴 파일은 재load가 남고 beam graph capture가 한 번 더 들어 이득이 0 이하다(capture 비용 미측정). quick meeting은 10 s 이상 catch-all chunk가 있어 0이다. 나머지 5개 항목은 chunk 길이 분포가 없어 확인 불가다(상한 3개 항목 x 1.2 s = 3.6 s, FLEURS 발화가 대개 10 s 이상이라 기대값은 0에 가깝다). 코드 사실은 맞다. `_whisper_chunk`(993-1084)가 건드리는 state는 `encodings.pop`, `detected` 읽기, `detections`, `detector`뿐이고, `_llm_chunk`는 state를 받지 않으며, sampling은 `fork_rng` 안에서 seed를 고정하고 되돌린다(stt_models.py:1128-1145). 그러나 '느려지는 item이 없다'는 구성으로 보장되지 않는다. 앞선 route가 chunk를 catch-all로 넘기면(SuspectTranscript, 예외, Granite load 실패) Whisper를 어차피 다시 올려야 하고, 그 파일은 검출 instance에서 치른 graph capture(`_capture`의 warm-up 2 step + capture, reorder graph)만큼 오늘보다 느려진다. 이 pass-on은 조기 decode 시점에 알 수 없다. 또 Whisper의 graph가 공유 `_graph_pool`에 Granite보다 먼저 잡혀, Granite 구간이 피크인 item(여유 90-171 MB)의 피크 CUDA가 달라질 수 있다. 조기 decode의 일시적 예외(OOM)를 그대로 재생하면 오늘은 성공했을 chunk가 untranscribed가 될 수 있으므로, SuspectTranscript와 ForeignScript 밖의 예외는 버퍼를 버리고 제 차례에 오늘처럼 decode해야 한다. 그 밖의 guard: `unload_between_tiers`가 켜져 있고 idle이 같은 모델일 때만 적용하고, `ctx.warn`을 job 순서대로 재생하며, 예외는 내용만 보관한다. 616-657행의 논리를 재생 쪽에 복제하므로 유지보수 위험이 크다(effort L). catch-all chunk 길이 분포, pass-on 빈도, capture 비용을 먼저 기록하고, 검출 instance의 decode가 새 instance의 decode와 bit 단위로 같은지 MSI에서 확인한 뒤에만 A/B한다(지금은 확인 불가).
- **동일 제안(병합됨)**: LGP-04, STB-02

#### LGP-11 · release의 `empty_cache`를 다음 load의 processor 로드와 겹친다
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 concurrency · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:859-867,1197-1202,2244-2248; src/audioanalizer/pipeline/stages/stt_models.py:135-148,198-205,701-702,857-858,1562-1567,2316-2317; src/audioanalizer/pipeline/stages/speaker_stt.py:292-294,432-436`
- **현재 동작**: release는 main thread에서 `gc.collect()`와 `empty_cache()`를 끝낸 뒤에야 다음 load를 시작한다(0.92 s / 6회, R42). 다음 load의 첫 일은 CUDA와 무관한 processor 로드다(701, 857, 1562, 2316행).
- **제안**: `_release`에서 dict 삭제와 `gc.collect()`는 그대로 하고 `empty_cache()`만 thread에서 시작한다. `_from_pretrained` 진입 때(가중치가 카드로 가기 전) 그 thread를 join한다. `_trim_cuda_cache`와 실패 경로의 `_empty_cuda_cache`도 진입 때 join한다. thread를 만들 수 없으면 inline으로 실행한다.
- **기대 효과**: release 1회는 0.92/6 = 약 0.15 s이고, gc.collect 몫을 R42의 gen2 평균(0.72-0.88 s / 19회 = 약 0.04 s)으로 추정하면 empty_cache와 삭제 몫은 회당 최대 약 0.11 s다. 뒤에 processor 로드가 오는 release 5회에 겹치면 상한은 약 0.5 s이고, `torch.cuda.empty_cache`가 GIL을 놓지 않으면 0이다(노트북에 torch가 없어 확인 불가). (분석가 원추정: release당 min(empty_cache 시간, processor 시간) x 4-5회로 최대 약 0.5 s다. release 0.15 s 중 empty_cache 몫이 얼마인지, `torch.cuda.empty_cache`가 GIL을 놓는지가 미확인이라 측정 필요다. GIL을 잡고 있으면 이득은 0이다.; 근거 유형: 측정 필요)
- **무손실 근거**: 가중치 복사와 graph capture 전에 join하므로 CUDA 쪽 순서는 현행과 같고 계산은 바뀌지 않는다.
- **잃을 수 있는 것**: R99의 graph 수명 hazard가 있어 새 capture 전에 join이 보장되어야 한다. 예외 경로에서 join이 빠지면 `memory_reserved` 판정이 흔들린다.
- **검증 방법**: 먼저 release를 삭제 / gc / empty_cache로 분해해 잰다. 적용 뒤 Stt 합과 피크 CUDA를 비교한다. router 테스트의 '다음 모델 load 전에 해제됨' 검사를 유지한다.
- **선행 기록**: R42 (0.92 s, OPEN), R90 (해제 순서 테스트), R99 (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 코드 사실은 모두 맞다: `_release`와 `_align_untimed`는 삭제, `gc.collect()`, `_empty_cuda_cache()`를 main thread에서 끝낸 뒤 다음 load로 가고, 네 모델의 load는 processor를 먼저 만든 뒤 `_from_pretrained`로 간다(DiCoW도 config와 processor가 먼저다). 이득은 미확인 두 가지에 달려 있다: release 0.15 s 중 empty_cache의 몫, 그리고 empty_cache가 GIL을 놓는지다. processor 로드는 GIL에 묶인 Python이라 GIL을 잡으면 R10, R37처럼 순서만 섞인다. 손실 시나리오는 join이 빠지는 경로다: 뒤에 `_from_pretrained`가 오지 않는 release(정렬할 segment가 없거나 aligner가 none이거나 DiCoW를 건너뛰는 파일에서 다음 CUDA 사용자가 AST나 laya인 경우)와 예외 경로에서 낡은 cache와 새 가중치가 겹쳐 피크 CUDA가 오를 수 있다. guard는 다음과 같다: Stt와 SpeakerStt의 끝(finally)에서도 join, thread 안의 예외를 join 때 다시 올림, CUDA가 아니면 inline, thread는 한 번에 하나, `gc.collect()` 뒤에만 시작(R99: 죽은 graph가 다 풀린 뒤). 먼저 release를 삭제 / gc / empty_cache로 나눠 재고, 적용 뒤 item별 `max_memory_reserved`와 JSON 동일성, router 테스트의 '다음 load 전에 해제됨' 순서를 확인한다.

#### STA-05 · 보관 encoding 32개의 한도가 coalesce로 사라질 chunk에도 쓰인다: 긴 파일에서 encoder 재실행이 남는다
- **등급**: 영향 B · 정확성 E1 · 공수 S · 우선순위 P1 · 분류 caching · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:204-206,550-552,911-930,981,997-1000,1556-1581,1826-1836`
- **현재 동작**: `_keep_encoding`은 검출 순서대로 `len(state.encodings) < _KEPT_ENCODINGS`인 동안만 보관한다. 그 뒤 `coalesce_chunks`로 합쳐진 chunk의 항목은 552행에서 버려진다. 따라서 합쳐질 chunk가 자리를 먼저 차지하고, 33번째부터의 chunk는 살아남아도 디코드 때 encoder를 다시 돈다(R69: 5회에 1.1 s, 회당 약 0.22 s). 버려질 항목도 `.to("cpu")` 복사 3.8 MB를 치른다.
- **제안**: 검출 중의 한도(일시적)와 coalesce 뒤의 한도를 나눈다. 검출 중에는 더 큰 일시 한도(예: 96개, 365 MB)까지 보관하고, 552행의 정리 뒤에 남은 것 중 시간순 앞쪽부터 최종 한도(오늘과 같은 32개 또는 측정으로 정한 값)만 남긴다. `state.detected`의 chunk는 합쳐지지 않으므로 우선 보관한다.
- **기대 효과**: 되찾는 slot당 약 0.22 s이고 상한은 32개 × 0.22 ≈ 7 s다. 실제 값은 '32개가 찬 뒤에도 살아남는 chunk 수'와 'coalesce로 버려진 보관 수' 중 작은 쪽에 달려 있어 긴 파일의 실측 없이는 확인 불가다. quick suite는 0 s다. (분석가 원추정: 추가로 살아남는 encoding 하나당 약 0.22 s이다. quick 회의는 한도에 닿지 않아 0이다. 60분 회의에서 catch-all로 가는 검출 chunk가 40-60개라면 약 2-6 s로 추정한다(개수는 가정이며 측정 필요).; 근거 유형: 측정 필요)
- **무손실 근거**: 보관하는 값은 같은 encoder 출력의 복사이고 `_encode`가 샘플 일치를 확인한 뒤에만 쓴다. 어느 chunk가 보관되는지만 달라지며 디코드 입력은 같다.
- **잃을 수 있는 것**: 검출 구간의 host RAM이 일시적으로 최대 243 MB 늘어난다. 실행의 peak RAM이 이 구간인지 뒤의 LLM load 구간인지 알 수 없으므로 측정 전에는 +10 % 규칙을 장담할 수 없다. 최종 한도를 32로 두면 정상 상태의 메모리는 오늘과 같다.
- **검증 방법**: router 테스트: 검출 chunk 40개 중 일부가 합쳐지는 계획에서 살아남은 chunk의 encode 호출 수가 줄고 segment는 같음을 확인한다. 60분 회의에서 Whisper encode 호출 수, peak RAM의 시점, Stt 시간을 A/B한다.
- **선행 기록**: R69 (채택: 한도 32개 그대로). 한도가 합쳐질 chunk에 소모되는 점과 긴 파일은 기록에 없다. (검증: 일부 선행)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 가능 · 판정 가드 조건부 유지. 한도가 검출 순서로 소모되고 552행에서 합쳐진 chunk의 항목이 버려지는 것은 맞다. 다만 `state.detected`의 chunk(먼저 도는 unknown loop)는 합쳐지지 않으므로(1562) 낭비는 `check` loop의 chunk에서만 생긴다. 메모리 수치는 과소다. `kept_encoding`은 sample 복사본도 들고 있어(STB-05: 항목당 최대 5.76 MB) 96개면 최대 553 MB, 오늘보다 일시 +369 MB이고, 그 시점이 run의 peak RAM인지는 확인 불가다. 속도 손실 시나리오도 있다. 33-96개가 보관되고 하나도 합쳐지지 않는 파일은 추가 GPU→CPU 복사(항목당 수 ms)만 치르고 얻는 것이 없다. guard: 일시 한도를 개수가 아니라 오늘의 최악 byte(32 × 5.76 MB)로 묶거나 STB-05(sample 복사 제거)와 함께 해서 RAM 증가를 0으로 만들고, 최종 한도는 32로 둔다. 어느 chunk가 seed되는지가 바뀌므로 '다시 encode한 값 == 보관한 값'(R69의 테스트 가정)에 기대는 E1이다. 먼저 60분 이상 파일에서 보관 수, 버려진 수, 한도 밖 생존 수를 센다.

#### STA-06 · 같은 Whisper를 한 실행에서 2-3번 올릴 때 processor를 매번 다시 만든다
- **등급**: 영향 B · 정확성 E1 · 공수 S · 우선순위 P1 · 분류 model-lifecycle · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:839-852,895-896,1302-1303; src/audioanalizer/pipeline/stages/stt_models.py:1555-1569,1487-1506`
- **현재 동작**: `_load`는 `self._models`에 없으면 `M.Whisper.load`를 부르고, load는 processor와 모델을 함께 만든다. 같은 repo가 검출용, catch-all route용, 소수 언어 재디코드용으로 파일당 2-3번 올라간다. Whisper의 processor 생성은 load당 0.24 s이다 [R26].
- **제안**: `Stt`에 `self._processors: dict[tuple[str, str], object]`를 두고 `Whisper.load(..., processor=None)` 인자를 추가하여, 같은 (kind, model)의 두 번째 load부터 보관한 processor를 넘긴다. processor는 device와 무관한 CPU 객체이고 수 MB이다. 실행 끝에서 비울지 유지할지는 RAM 측정으로 정한다.
- **기대 효과**: Whisper 재load당 최대 0.24 s다. 이 수치는 `_fastload` 이전의 cProfile 값이라(R26) plain timer로는 더 작을 수 있다. quick meeting은 재load 1회(1.22 s 안)이므로 약 0.1-0.24 s이고, minority redecode까지 있으면 그 두 배다. (분석가 원추정: Whisper 재load마다 약 0.24 s이다. quick 회의는 재load 1회이므로 약 0.24 s이고, 소수 언어 재디코드가 있는 파일은 약 0.48 s이다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 같은 파일에서 결정적으로 만들어지는 객체를 다시 쓴다. 이 코드가 쓰는 processor 기능(feature extractor, `tokenizer.decode`, `get_prompt_ids`)은 상태를 바꾸지 않는다.
- **잃을 수 있는 것**: 1556행의 load 본문은 읽지 못했고 같은 파일의 다른 load(696-704, 2307-2319)와 R26에 근거한다. transformers가 tokenizer의 상태를 바꾸는 경로(`set_prefix_tokens`)가 generate에서 불리면 E0가 깨지므로 테스트로 확인해야 한다.
- **검증 방법**: 테스트: 재사용한 processor와 새로 만든 processor로 같은 clip의 features, `decode`, `get_prompt_ids`가 같음을 확인한다. `Whisper.load`에 타이머를 걸어 두 번째 load의 시간을 A/B한다.
- **선행 기록**: R26 (열린 항목 15: load당 processor 0.24 s가 이름만 올라 있다), R117 (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. `Whisper.load`가 load마다 `WhisperProcessor.from_pretrained`를 부르는 것(stt_models.py:1562)과 세 호출 지점을 확인했다. wrapper가 쓰는 processor 기능은 `tokenizer.decode`(1699), `feature_extractor`(1716), `get_prompt_ids`(1819), `tokenizer.encode`(1930)뿐이고 `set_prefix_tokens` 호출은 없다. tokenizer는 호출마다 내부 truncation/padding 상태를 다시 설정하는 가변 객체이므로 E0가 아니라 E1로 보고 테스트로 증명해야 한다. guard는 다음과 같다. key에 (repo, cache_dir, offline)을 넣는다. Stt 호출 끝에서 비워 뒤 stage의 피크 RAM을 건드리지 않는다. Granite 구간에 processor가 남아 늘어나는 RSS를 잰다. `load`의 signature를 바꾸면 테스트 fake의 `load`가 깨지므로 cache를 `stt_models` 안에 두거나 인자를 선택적으로만 넘긴다. STA-03이 재load를 없애는 파일에서는 이 이득이 사라지므로 합산하지 않는다.

#### STB-03 · `plan_chunks`의 조각별 전수 스캔 셋(`_speaker_at` O(P·D), `_inherit_posteriors` O(Pu·Pk), `span_language` O(P·Ls))을 bisect로 바꾼다
- **등급**: 영향 B · 정확성 E1 · 공수 S · 우선순위 P1 · 분류 algorithmic-complexity · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:1504-1511,1786-1793,1796-1819,1937-1948`
- **현재 동작**: 조각마다 `_speaker_at`이 `for d in diar`로 diar 전체를 훑는다(P·D회). `_inherit_posteriors`는 근거 없는 조각마다 `known` 전체에서 `same` list를 만들고 `min(..., key=gap)`을 한다(Pu·Pk회). `span_language`도 span 전체를 훑는다. 5분 회의에서는 ms 단위지만 파일 길이의 제곱으로 늘고, STT가 없는 laptop profile에는 잡히지 않았다.
- **제안**: (a) `plan_chunks` 시작에서 diar를 start로 정렬한 index, `starts`, end의 누적 최댓값 `pmax`를 한 번 만든다. 조각마다 `lo = bisect_right(pmax, start)`, `hi = bisect_left(starts, end)`로 후보를 좁히고 원래 list index 오름차순으로 같은 식(`ov > best_ov`)을 적용한다. (b) 화자별 known index list와 전체 known list에서 bisect로 i의 좌우 최근접 둘만 `(gap, j)`로 비교하고, 60 s 조건은 그 최솟값에 적용한다. (c) `span_language`는 spans가 시간순일 때 같은 prefix-max bisect를 쓰고, 아니면 기존 scan으로 돌아간다.
- **기대 효과**: `_speaker_at`만 100분 회의에서 P·D ≈ 5-12백만 회 × 0.3-0.4 µs ≈ 1.5-5 s이고 길이의 제곱으로 는다(P, D는 quick 회의의 추정치를 20배씩 늘린 가정이며 미측정). `_inherit_posteriors`는 0.05-0.5 s, `span_language`는 span 수가 적어 0.02 s 이하다. quick 회의는 약 0.01 s다. (분석가 원추정: 100분 회의에서 P≈2,000, D≈3,000을 가정하면 `_speaker_at`만 6×10^6회 × 약 0.3 µs ≈ 2 s이고 길이의 제곱으로 는다. 변경 뒤에는 O(P·(log D + 겹침 수))다. 실제 P, D와 시간은 측정 필요다.; 근거 유형: 정적 추정)
- **무손실 근거**: 건너뛰는 diar 원소는 모두 겹침이 0 이하라 `ov > best_ov`(초기값 0.0)를 만족할 수 없고, 후보는 원래 순서로 같은 산술을 거친다. 조각은 시간순, 비중첩, 양의 길이라 gap이 좌우 각 방향으로 엄격 단조이므로 좌우 최근접 둘의 `(gap, j)` 최솟값이 기존 `min`과 같은 원소다.
- **잃을 수 있는 것**: diar나 spans가 start 순이 아닐 때를 위해 정렬 index와 fallback이 필요하다. 길이 0인 조각이 생기면 단조성 논증이 깨지므로 그 경우는 기존 scan으로 보낸다. 그 밖에는 없다.
- **검증 방법**: 무작위 입력(맞닿은 조각, 겹치는 diar, 동률 포함)에서 옛 함수와 새 함수의 반환이 같음을 property test로 확인한다(`posterior`는 `is`로 비교). 100분 회의에서 `plan_chunks` timer를 전후로 잰다.
- **선행 기록**: 없음 (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 세 scan은 코드대로다(1510, 1786-1793, 1809-1819, 1941-1944). (a)는 건너뛰는 segment의 겹침이 0 이하이고 `ov > best_ov`가 0.0에서 시작하므로 동치이며, 후보를 원래 list index 순서로 되돌려야 동률에서 같은 화자가 나온다. (b)는 `union_spans`(base.py:237-245, 빈 span 제거)와 `split_long_region`이 시간순, 비중첩, 양의 길이 piece를 내므로 성립한다. 다만 float 뺄셈 뒤 같은 gap이 되는 왼쪽 동률을 STA-07처럼 가장 작은 j까지 따라가고, 정렬과 비중첩을 O(P)로 확인해 아니면 옛 scan으로 보내야 한다. (c)는 이득이 없으므로 빼는 것이 낫다(cover 합산 순서를 지켜야 하는 코드만 는다). NaN 시각과 정렬되지 않은 diar는 옛 scan으로 보내고, 무작위 300건(동률, 맞닿은 piece, 화자 None, 빈 diar 포함) property test로 반환값과 `posterior` 객체 동일성을 확인한다. 채택 전에 60분과 100분 회의에서 `plan_chunks` 타이머로 P, D와 시간을 먼저 잰다.
- **동일 제안(병합됨)**: STA-04, STA-07

#### STB-04 · 감지 pass의 언어 순위를 `_Pass`에 보관해 같은 청크의 강제 언어 veto와 무강제 decode가 decoder step을 다시 돌리지 않게 한다
- **등급**: 영향 B · 정확성 E1 · 공수 S · 우선순위 P1 · 분류 redundant-work · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:911-930,997-1006,1826-1836,2042-2058; src/audioanalizer/pipeline/stages/stt_models.py:1582-1593,1606-1608,1765-1798,1803-1812`
- **현재 동작**: `_detect_unknown`이 받은 `probs`(전체 언어 순위)는 posterior로 접힌 뒤 버려진다. 같은 청크가 감지 모델과 같은 Whisper 가중치로 가면 `forced_language_veto`가 `detect_language`를 다시 부른다. encoder는 R67, R69로 재사용되지만 `_language_probs`(decoder 1 step, softmax, `.cpu()`)는 다시 돈다. 929-930행이 `chunk.language = top`으로 둔 청크는 veto가 항상 None인데도 호출하고, 언어가 None인 decode는 `transcribe` 안에서 같은 step을 또 돈다.
- **제안**: `_Pass.ranked: dict[(start_sec, end_sec), (top, prob, ranked)]`에 감지 결과를 넣고 551-552행과 같은 필터로 coalesce 뒤에 정리한다. `_whisper_chunk`에서 route가 `Route("whisper", cfg.model)`과 `_same_model`일 때만 꺼내 `forced_language_veto(..., detected=...)`에 넘긴다. `Whisper.transcribe`에 `detected=(language, probability)` 인자를 더해 `language is None`일 때 `_language_probs`를 건너뛴다.
- **기대 효과**: 없어지는 것은 decoder 1 step, softmax, `.cpu()` 동기화로 호출당 약 15-30 ms다(251 ms − encoder 약 220 ms; 이 경로에서 feature는 이미 다시 만들지 않는다). 회의에서는 veto 2회와 무강제 decode 최대 3회라 0.04-0.15 s이고, 감지를 거친 catch-all Whisper 청크가 많은 파일에서는 청크당 1회(보관 한도 32개까지)다. (분석가 원추정: 호출당 약 20-30 ms다(감지 251 ms − encoder 약 220 ms − feature 7-11 ms). 회의는 veto 2회(R69)와 무강제 decode 최대 3회로 약 0.05-0.15 s다. Whisper catch-all 위주의 긴 파일은 청크당 1-2회다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 같은 가중치와 같은 encoder 출력에서 같은 kernel이 내는 값을 다시 계산하는 대신 보관한 값을 쓴다. 두 호출의 순위가 bit 단위로 같음은 실제 모델 test로 증명해야 한다(R72가 순위의 bit 동일을 기록한다).
- **잃을 수 있는 것**: 다시 load한 모델의 step이 첫 load와 bit 단위로 같다는 가정에 기댄다(R69와 같은 가정). key가 (start, end)이므로 coalesce로 바뀐 청크와 다른 가중치의 route에는 쓰지 않는다. 메모리는 청크당 약 100쌍의 list다.
- **검증 방법**: fake Whisper로 `_language_probs` 호출 수 감소와 같은 segments, warnings를 확인한다. MSI에서 회의 35 clip의 보관 순위와 재계산 순위를 bit 비교하고 회의 A/B로 출력 0 diff를 본다.
- **선행 기록**: R67, R69, R72 (R72는 감지 자체를 빠르게 하려던 시도다. 본 제안은 반복 호출을 없앤다) (검증: 일부 선행)
- **검증 판정**: 사실 부분 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 순위가 버려지고 veto와 무강제 decode가 `_language_probs`를 다시 도는 것은 맞다. 다만 두 가지가 부정확하다: 'veto가 항상 None'은 `canonical_lang`과 `_CANONICAL_TO_WHISPER`(`jv` -> `jw` 하나뿐)의 왕복이 같은 code를 줄 때만 성립하고(`canonical_lang`은 읽지 못해 확인 불가), veto와 무강제 decode는 한 청크의 첫 decode에서 서로 배타라 '청크당 1-2회'는 ValueError fallback이 아니면 1회다. STA-08과 같은 변경이므로 하나로 합쳐야 한다. 손실 시나리오: (start, end) key만으로는 sample 동일성이 검증되지 않고, `set_sdpa`가 바뀌면 다른 kernel의 값이 되며, 두 번째 감지가 OOM으로 실패하던 드문 경로에서는 지금은 강제 언어가 유지되지만 보관 값으로는 veto가 설 수 있다. guard: 순위를 `_last_encoding`과 `kept_encoding` / `seed_encoding`의 tuple에 함께 실어 `_encode`의 `np.array_equal` 일치와 999행의 `_same_model` 조건을 통과할 때만 쓰고, `set_sdpa`가 바뀌면 버린다. 이렇게 하면 `forced_language_veto`와 `transcribe`의 signature도 그대로다. bit 동일은 R67, R69와 같은 가정(다시 load한 가중치의 같은 kernel)이므로 MSI에서 회의 35 clip의 보관 순위와 재계산 순위를 bit 비교하고 회의와 mix_de의 출력 0 diff를 본다. 호출 수를 세는 fake Whisper 테스트는 고쳐야 한다.

#### STA-01 · 대안 언어 decode의 sampling 시도를 log-probability 상계로 조기 중단한다 (R116의 새 각도)
- **등급**: 영향 B · 정확성 E1 · 공수 L · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:1037-1058,2268-2279; src/audioanalizer/pipeline/stages/stt_models.py:1127-1145,1642-1687,1824-1901,1932-1970,2024-2047`
- **현재 동작**: `_whisper_chunk`는 대안 언어가 있으면 `_whisper_decode(model, clip, alt, cfg, digits)`를 끝까지 돌리고 `other.avg_logprob > out.avg_logprob`일 때만 채택하며, 아니면 `other`를 통째로 버린다. `decode_with_fallback`은 실패마다 다음 온도로 넘어가 최대 6회의 generate + `_score`를 한다. 회의에서 이 호출 하나가 Whisper route 14.69 s 중 9.14 s이다 [R116]. 캠페인 전 프로파일에서는 대안 decode가 전사 시간의 56-68 %였고 하나도 이기지 못했다 [R116].
- **제안**: 대안 decode에만, 그리고 `prompt == []`일 때만 `beat=out.avg_logprob`를 `_whisper_decode` → `transcribe` → `_finish`로 넘긴다. sampling 시도(temperature > 0, 1행)의 generate에 logits processor를 맨 앞에 두어 직전 step의 raw `log_softmax`에서 방금 뽑힌 토큰의 값을 GPU에서 누적(S_k)하고, StoppingCriteria가 `S_k < (room + 1) * beat - margin`이면 멈춘다(room = `_max_tokens - len(init) - 1` = 443). 중단된 시도는 '미만' 표지로 남기고 다음 온도로 간다. 완료된 시도 중 채택 가능한 것(통과하면서 avg > beat, 또는 전부 실패 뒤 pool 최댓값 > beat)이 없으면 `other = None`을 돌려준다. 채택 가능한 것이 나오면 중단된 시도를 같은 seed로 끝까지 다시 돌려 오늘의 `decode_with_fallback`을 그대로 평가한다. temperature 0의 beam 시도는 손대지 않는다.
- **기대 효과**: 측정 전에는 확인 불가다. 9.14 s 중 temperature 0의 beam 시도(약 17 ms/step)는 그대로 남고 sampling 5회만 대상이다. 속도 손실을 없애는 임계((room+1)·min(beat, -1.0) ≈ -444 nat)로는 100-150 토큰짜리 시도가 걸리지 않으므로 quick 회의는 0-1 s, 길게 폭주하는 고온 시도(R116의 25 s, 103 s 사례)에서만 수 초로 본다. (분석가 원추정: 측정 필요. 중단 시점은 S_k가 444 × beat를 넘는 step이다(beat −0.25면 −111). 토큰 평균 −2 nat의 시도는 약 56 토큰, −4 nat의 시도는 약 28 토큰에서 멈춘다. 9.14 s 호출의 시도별 토큰 수와 avg_logprob가 로그에 없어 회의의 절감은 0-5 s 범위로만 말할 수 있다. 대안 decode가 길게 폭주하는 파일(R116의 25 s, 103 s 사례)에서 이득이 가장 크다.; 근거 유형: 측정 필요)
- **무손실 근거**: 토큰 log-probability는 모두 0 이하이고 `_score`는 `tokens[:room]`과 EOT의 평균을 내므로 최종 avg_logprob ≤ S_k / (room + 1) < beat이다. 그런 시도는 통과하든 침묵이든 실패하든 `other`가 채택되지 않는 결과만 낳고, 채택되지 않은 `other`는 1058행 이후 어디에도 쓰이지 않는다. 판정이 갈릴 수 있는 경우는 전체 재실행으로 되돌아가므로 최종 JSON은 같다.
- **잃을 수 있는 것**: 채택 가능한 시도가 뒤에 나오는 드문 경우 중단된 앞부분을 다시 돌리므로 그 파일은 그만큼 느려진다. generate step의 logits와 teacher-forced `_score`의 logits는 fp16 반올림만큼 다르므로 margin(예: 2 nat + 경계의 2 %)이 있어야 한다. keywords가 있으면 `_score`가 prompt를 버릴 수 있어(1942-1943행) 상계가 성립하지 않으므로 그때는 끈다. `strip_whisper_fillers`와 `whisper_digits`가 avg_logprob를 바꾸지 않는다는 가정은 코드로 확인해야 한다.
- **검증 방법**: 먼저 9.14 s 호출에서 시도별 (온도, 토큰 수, avg_logprob, 압축비, 초)를 기록해 절감을 산정한다. 동치 테스트: 작은 무작위 Whisper(float64)로 beat를 바꿔 가며 가지치기 판정과 전체 실행의 채택 여부, 채택된 `WhisperTranscript`가 같은지 확인한다. A/B는 quick 회의와 mix_de, 그리고 대안 decode가 많은 VoxPopuli 세션으로 한다.
- **선행 기록**: R116 (기각: '점수를 모르면 건너뛸 수 없다'). 다른 점: 점수 자체가 아니라 그 상계만 쓰고, 판정이 갈리면 전체 실행으로 되돌아간다. R75 (seed 고정)가 재실행의 재현성을 준다. (검증: 기각 이력 있으나 새 각도)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 가능 · 판정 가드 조건부 유지. 확인한 사실: 채택 조건(stt.py:1048-1050), room 443, `_seeded`가 generate 호출마다 같은 seed를 fork_rng 안에서 주므로 중단이 뒤 시도와 전역 난수를 바꾸지 않는다(stt_models.py:1127-1145, 1864), strip_whisper_fillers와 whisper_digits는 avg_logprob를 그대로 넘긴다(1059, 1086). 빠진 점 1: `_generate_many`는 `_text_tokens`로 첫 special token(>= eot)에서 자른 뒤 `_score`하므로(1888-1901) 그 뒤 토큰까지 더한 S_k는 상계가 아니다. 누적을 첫 token >= eot에서 멈춰야 한다(suppress 목록이 그런 token을 모두 막는지는 확인 불가). 빠진 점 2(속도 손실): 상계 < beat로 중단된 시도가 오늘은 통과(avg >= -1.0, 압축비 <= 2.4)하거나 silence로 fallback을 끝냈을 수 있는데, 제안은 다음 온도로 계속 가므로 그 chunk는 오늘보다 느려진다. guard는 임계를 min(beat, WHISPER_MIN_LOGPROB) 기준으로 잡고, prompt가 빌 때 시도마다 같은 no_speech_prob(position 0의 logits)이 0.6에서 충분히 떨어져 있을 때만 켜는 것이다. 그러면 중단된 시도는 반드시 '실패'이고 재실행은 'loop인 완료 시도만 beat를 넘는' 좁은 경우로 줄지만 이득도 크게 준다. generate의 cache된 fp16 logits와 `_score`의 logits 차이는 증명이 아니라 margin으로만 막으므로, 먼저 대안 decode의 시도별 (온도, 토큰 수, avg_logprob, 압축비, no_speech, 초, |S_gen - S_score|)를 기록해 두 임계의 절감과 느려지는 chunk 수를 offline으로 재생한 뒤에 구현을 정한다.

### 6.7.4 채택 후보 (영향 C: 미세 최적화 · 코드 건강)

#### LME-03 · 단계별 RSS/CUDA 장부를 만든다: 두 번째 모델을 쓰면 호스트 RAM이 약 1.3 GB 더해지는 원인이 미상이다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 dev-loop · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:839-867; src/audioanalizer/pipeline/stages/stt_models.py:208,259; src/audioanalizer/_fastload.py:41-51,270-280`
- **내용**: registry 3.1의 피크 RAM은 Granite만 쓰는 fleurs_en_us가 2623 MB, Whisper만 쓰는 fleurs_ja_jp가 2686 MB이다. Whisper 감지 뒤 Granite를 쓰는 ls_other는 4003 MB인데 피크 CUDA는 4797 MB 대 4804 MB로 같다. 즉 먼저 쓴 모델에 딸린 호스트 메모리 약 1.3 GB가 `_release`(del, gc.collect, empty_cache) 뒤에도 남는 것으로 보인다. 코드에서 프로세스 수명으로 남는 것은 `_GRAPH_POOL`, `_SUPPRESS_PATCHED`, pinned 128 MB뿐이라 설명이 안 된다. → 개발용 타이머 옵션에 각 로드와 해제 직후의 `psutil.Process().memory_full_info()`(rss, uss, peak_wset), `torch.cuda.memory_allocated/reserved`, pinned host 통계를 한 줄씩 기록한다. Whisper 로드와 해제 뒤 Granite를 로드하는 단독 스크립트로 해제 뒤 RSS가 기준선으로 돌아오는지 확인한다. 돌아오지 않으면 `gc.get_referrers`와 DLL 로드 목록(cuDNN, cuBLAS, cuFFT)으로 보유자를 가른다.
- **효과와 무손실 근거**: 계측 자체의 이득은 0이다. ls_other의 초과분 약 1.3-1.4 GB(4003 대 2623 MB) 가운데 해제 가능한 몫이 있으면 그만큼 피크 RAM이 내려가지만 원인이 미상이라 추정할 수 없다. (로그에서 유도) / 계측만 추가한다. 이후의 수정은 원인에 따라 따로 등급을 매긴다.
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 구성상 없음 · 판정 가드 조건부 유지. 수치는 registry 3.1 표와 맞지만 추론의 전제가 틀렸다. fleurs_en_us도 Whisper 검출(8.2-8.3 s, R73) 뒤 Granite를 쓰는데 2623 MB다. fleurs_ko_kr는 Qwen3-ASR set인데 2263 MB다. 따라서 '두 번째 모델이면 +1.3 GB'는 성립하지 않는다. ls_other가 다른 점은 50 발화, Whisper 두 번 load(R117), aligner 쪽 RAM 민감도(R120: 3999 → 5139 MB)다. 질문을 'ls_other가 fleurs_en_us보다 더 들고 있는 것이 무엇인가'로 바꿔 장부를 만들 가치는 있다. process 수명으로 남는 것이 세 가지뿐이라는 진술은 확인 불가다. guard는 다음과 같다. 기본은 꺼 둔다. psutil은 accelerate가 끌어오는 의존성(pyproject.toml:38)이라 lazy import하고 없으면 건너뛴다. Windows에서 `memory_full_info`는 느리므로 `memory_info`의 peak_wset을 기본으로 쓴다. 원인에 따른 수정은 따로 심사한다.

#### STA-10 · `_check_labels`가 실행마다 두 번 `Lexicons`를 새로 만들어 stopwords.json을 다시 읽는다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:1258-1264; src/audioanalizer/pipeline/stages/stt.py:557-558; src/audioanalizer/pipeline/stages/stt.py:1160-1161; src/audioanalizer/pipeline/stages/stt.py:2077-2084; src/audioanalizer/text/lexicons.py:127-137`
- **내용**: `_check_labels`는 호출마다 `distinctive_function_words(Lexicons(ctx.config.data_dir))`를 실행한다. 새 `Lexicons`는 캐시가 비어 있어 stopwords.json을 읽고 파싱한 뒤 6개 언어의 집합과 차집합을 만든다. `_align_untimed`와 `__call__`에서 한 번씩, 실행당 두 번이다. → `Stt.__call__`에서 `cfg.text_language_check`가 참일 때 한 번 계산해 `_Pass`의 필드에 두고 두 호출이 그것을 쓴다. 여러 파일을 한 process에서 돌릴 때는 (경로, `st_mtime_ns`, `st_size`)를 키로 하는 모듈 수준 캐시를 쓴다.
- **효과와 무손실 근거**: 측정 필요(stopwords.json의 크기를 모른다). 파일 읽기와 JSON 파싱 한 번, 집합 6개 생성 한 번으로 ms 단위이다. (측정 필요) / 같은 파일에서 같은 함수로 만든 불변 값(frozenset의 dict)을 다시 쓴다.

#### STA-11 · `piece_posterior`가 piece마다 `windows[k:]` 슬라이스를 복사한다: O(P·L)
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 data-structure · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:1668; src/audioanalizer/pipeline/stages/stt.py:1771; src/audioanalizer/pipeline/stages/stt.py:1779`
- **내용**: `for w in windows[bisect.bisect_right(ends, start):]`는 bisect 위치부터 끝까지의 list를 새로 만든 뒤 몇 개만 보고 `break`한다. piece마다 평균 L/2개의 참조를 복사한다. `_geometric_pool`도 같고, 그 안에서 스칼라마다 `np.log`를 부른다. → index로 돈다: `k = bisect.bisect_right(ends, start)` 뒤 `while k < len(windows)`로 같은 본문을 실행한다. `_geometric_pool`의 `np.log`는 스칼라 float에 대해 `math.log`와 비트가 같은지 테스트로 확인한 경우에만 바꾼다.
- **효과와 무손실 근거**: 100분 파일에서 P ≈ 3000, L ≈ 4000이면 참조 복사 약 600만 회로 약 0.02-0.05 s이다. quick 회의는 측정 불가 수준이다. (정적 추정) / 같은 window를 같은 순서로 방문하고 같은 연산을 한다. 슬라이스 복사만 없어진다.

#### STA-12 · `_to_stt_rate`가 Stt와 SpeakerStt에서 각각 전체 파일에 실행된다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:520; src/audioanalizer/pipeline/stages/stt.py:2260-2265; src/audioanalizer/pipeline/stages/speaker_stt.py:464`
- **내용**: 두 단계가 각각 `_to_stt_rate(ctx.audio, ctx.sample_rate)`를 부른다. `sr == 16000`이면 `np.asarray`로 비용이 없지만, 아니면 `resample_poly`가 전체 파일에 두 번 돈다. → Stt가 만든 16 kHz 배열을 `ctx.extras`에 (`id(ctx.audio)`, `ctx.sample_rate`)와 함께 두고 SpeakerStt가 일치할 때 그것을 쓴다. 일치하지 않으면 오늘처럼 계산한다.
- **효과와 무손실 근거**: 측정 필요: `ctx.sample_rate`가 16000이면 0이다. 다른 rate이면 파일 길이에 비례하는 `resample_poly` 한 번이 없어진다. (측정 필요) / 같은 입력에 같은 함수를 적용한 결과를 다시 쓴다.

#### STA-14 · MixedChunk 뒤의 `_decode_ahead`가 이미 디코드해 둔 chunk를 다시 디코드한다 (기본 설정에서는 실행되지 않는 경로)
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:607-628; src/audioanalizer/pipeline/stages/stt.py:2212-2235`
- **내용**: 609-613행은 현재 job이 `ahead`에 없으면 `batch[i:i + size]` 전체를 `_decode_ahead`에 넘긴다. MixedChunk로 part가 `batch[i:i]`에 끼어들면 다음 호출의 범위에 이미 `ahead`에 있는 뒤쪽 chunk가 들어가 다시 디코드되고 덮어써진다. 기본 설정에서는 Granite가 언어를 돌려주지 않아 MixedChunk가 없고(stt_models.py:742) Qwen3-ASR는 한 번에 하나이므로 실행되지 않는다. `stt.llm_batch`를 2 이상으로 준 Qwen3-ASR에서만 일어난다. → `_decode_ahead`에 넘기는 목록을 `[j.chunk for j in batch[i:i + size] if id(j.chunk) not in ahead]`로 한다.
- **효과와 무손실 근거**: 기본 설정에서는 0이다. `stt.llm_batch`를 쓰는 구성에서는 MixedChunk 하나당 최대 size − 1개 chunk의 중복 디코드(chunk당 약 2 s [R111])가 없어진다. (정적 추정) / 기본 설정에서는 이 경로가 실행되지 않으므로 출력이 같다. 주의: `stt.llm_batch` ≥ 2와 Qwen3-ASR의 구성에서는 그 chunk들이 두 번째가 아닌 첫 번째 batch의 결과를 갖게 되어 그 구성의 출력이 달라질 수 있다(그 구성 안에서는 E3).

#### STB-05 · 보관 encoding이 clip 샘플 복사본까지 들고 있다: 항목당 최대 5.76 MB (주석은 3.8 MB)
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 memory-ram · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:204-206; src/audioanalizer/pipeline/stages/stt.py:461-464; src/audioanalizer/pipeline/stages/stt.py:1826-1836; src/audioanalizer/pipeline/stages/stt_models.py:1773; src/audioanalizer/pipeline/stages/stt_models.py:1781-1798`
- **내용**: `kept_encoding()`은 `_last_encoding`의 clip 복사본(float32, 30 s면 1.92 MB)과 hidden(1500 × 1280 fp16 = 3.84 MB)을 함께 돌려준다. `state.encodings`는 이를 최대 32개까지 speech LLM 구간 내내 host에 둔다. 최악 184 MB 중 61 MB가 `audio`에 이미 있는 샘플의 복사본이다. → `_keep_encoding`에 `audio`를 넘겨 tuple의 clip 자리에 `_clip(audio, chunk.start_sec, chunk.end_sec)` view를 넣어 저장한다. `seed_encoding`과 `_encode`의 `np.array_equal` 비교는 값이 같아 그대로 통과한다. stage 끝에서 `forget_encoding`을 불러 view를 놓는다.
- **효과와 무손실 근거**: 최대 61 MB다(32개 × 30 s). 회의에서는 보관 5개(R69)로 10 MB 이하다. 시간 변화는 없다. (정적 추정) / 같은 샘플 값을 가리키는 view이고 stage 동안 `audio`는 변경되지 않는다.

#### STB-06 · `_find_item`이 정렬된 단어마다 정규식을 compile한다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 caching · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:2409-2417; src/audioanalizer/pipeline/stages/stt_models.py:2431-2435; src/audioanalizer/pipeline/stages/stt.py:1185`
- **내용**: `words_from_alignment`가 item마다 `re.compile(r"[^\w\s]*".join(map(re.escape, token)))`을 부른다. `re` 내부 cache가 넘치면 같은 단어도 다시 compile하고, transformers의 load도 같은 cache를 쓴다(R20). 호출 수는 정렬된 단어 수 W다. → `@functools.lru_cache(maxsize=4096)`를 붙인 `_item_pattern(token)`이 compile된 pattern을 돌려주게 하고 `_find_item`은 `.search(text, cursor)`만 한다.
- **효과와 무손실 근거**: 측정 필요다. cache miss마다 수십 µs의 compile이고, 100분 파일(단어 약 1.5만 개 가정)에서 0.1-0.5 s로 추정한다. 5분 회의에서는 수십 ms 이하다. (측정 필요) / 같은 pattern 문자열의 compile 결과를 재사용할 뿐이고 검색 호출은 같다.

#### STB-09 · `state.suspects`가 `id(chunk)`를 key로 쓰는데 `split_borrowed`의 part는 도중에 해제될 수 있어 id가 재사용될 수 있다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 correctness-bug · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:442-446; src/audioanalizer/pipeline/stages/stt.py:619-621; src/audioanalizer/pipeline/stages/stt.py:632-634; src/audioanalizer/pipeline/stages/stt.py:674-676`
- **내용**: 계획된 청크는 `chunks` list가 잡고 있어 안전하다. `split_borrowed`가 만든 part는 job만 참조하므로 다른 route가 성공적으로 decode한 뒤 그 반복의 `batch`와 `done`이 바뀌면 해제된다. 그 part의 suspect 기록은 `state.suspects`에 남는다. 뒤의 Qwen 반복에서 새로 만든 part가 같은 id를 받고 모든 route에서 실패하면 `_keep_repeated`가 죽은 part의 세그먼트를 그 part의 것으로 채택한다. → 기록에 청크 자체를 함께 넣는다(`state.suspects[id(chunk)] = (chunk, [...])`). 조회할 때 `entry[0] is chunk`를 확인한다. 강한 참조가 생기므로 id 재사용도 일어나지 않는다.
- **효과와 무손실 근거**: 시간 이득은 없다. 드문 연쇄(MixedChunk 분할, suspect, 다른 route의 성공, 이후 또 다른 분할 part의 전 route 실패)에서 잘못된 텍스트가 중복 출력되는 것을 막는다. (정적 추정) / id가 재사용되지 않는 모든 run에서 조회 결과가 같다. 재사용된 경우에만 잘못된 채택이 사라진다.

#### STB-10 · `whisper_digits`가 같은 token 열에 `alpha2digit`와 `difflib`을 두 번 돌린다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:1063-1075; src/audioanalizer/text/numbers.py:146-210; src/audioanalizer/pipeline/stages/speaker_stt.py:495`
- **내용**: `numbers.to_digits(out.text)`가 `text.split()`에 `digit_groups`를 돌리고, 바로 뒤에 `numbers.digit_groups([w.text.strip() for w in out.words])`가 다시 돈다. 공백으로 단어를 나누는 언어에서는 두 token 열이 보통 같아 `alpha2digit`와 `SequenceMatcher`가 transcript마다 두 번 실행된다. digit 경로와, `spelled_numbers != "off"` 조건(speaker_stt.py:495, 다음 행은 읽지 않았다) 아래 DiCoW 결과에서 돈다. → `tokens`의 `groups`를 먼저 구한다. `lang`이 ja가 아니고 `tokens == out.text.split()`이면 text를 `to_digits`와 같은 식(선행 공백 + 치환한 token의 `" ".join`, groups가 비면 원문)으로 만든다. 그 밖에는 지금처럼 두 번 부른다.
- **효과와 무손실 근거**: 측정 필요다. transcript당 `alpha2digit` 1회와 `SequenceMatcher` 1회(30 s 청크에서 ms 이하로 추정)를 줄인다. 회의의 DiCoW 창 수는 32개 이하다. (측정 필요) / token 열이 같을 때 `to_digits`가 내부에서 계산하는 groups와 같은 값을 재사용하고 같은 join을 한다.

#### STB-11 · `_check_labels`가 run마다 두 번 `Lexicons`를 새로 만들어 stopwords.json을 다시 읽고 6개 집합을 다시 만든다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 caching · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:557-558; src/audioanalizer/pipeline/stages/stt.py:1160-1161; src/audioanalizer/pipeline/stages/stt.py:1262; src/audioanalizer/pipeline/stages/stt.py:2077-2084; src/audioanalizer/text/lexicons.py:127-145`
- **내용**: `_align_untimed`와 `__call__`이 각각 `distinctive_function_words(Lexicons(ctx.config.data_dir))`를 부른다. 새 `Lexicons`는 cache가 비어 있어 JSON을 다시 parse한다. `stopwords(k)` 6회는 매번 `_load`의 dict comprehension과 `list(v)` 복사를 거친다. 파일이 여럿인 session에서는 파일마다 반복된다. → stage instance에 `self._own_words: dict[(str(data_dir), mtime_ns, size), dict[str, frozenset]]`를 두고 stopwords.json의 stat이 같으면 재사용한다.
- **효과와 무손실 근거**: 측정 필요다. run당 JSON parse 1-2회와 집합 구성(각 ms 수준으로 추정)을 줄인다. (측정 필요) / 같은 파일 내용에서 만든 같은 frozenset을 재사용한다. key에 파일 stat이 들어간다.

#### STB-12 · `_chunk_rate`를 청크마다 두 번 계산한다 (sparse 검사 안과 직후의 rate 기록)
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:653-657; src/audioanalizer/pipeline/stages/stt.py:753-757; src/audioanalizer/pipeline/stages/stt.py:1906-1913`
- **내용**: `_redecode_sparse`가 `done`의 모든 청크에 `_chunk_rate`(세그먼트 text의 join과 `split`, 또는 문자별 `isalnum`)를 계산한다. 바로 뒤의 `for job, segs in done` loop가 같은 계산을 다시 한다. 재decode로 바뀐 청크만 값이 달라진다. → `_redecode_sparse`가 index별 rate list를 돌려주고 `done[i]`를 바꾼 index만 None으로 표시한다. 뒤의 loop는 None인 것만 다시 계산한다. sparse 검사가 꺼진 경우는 지금처럼 loop에서 계산한다.
- **효과와 무손실 근거**: 청크당 text 길이에 비례하는 연산 1회(µs 단위), 전체 O(총 문자 수)의 절반이다. 회의에서 1 ms 미만으로 추정한다. (정적 추정) / 바뀌지 않은 (chunk, segs)에 대한 같은 순수 함수 값을 재사용한다.

#### STB-13 · `relabel_spans`가 span마다 전체 세그먼트를 훑는다 (O(Ls·N))
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 algorithmic-complexity · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:2087-2104; src/audioanalizer/pipeline/stages/stt.py:2119-2120`
- **내용**: `_words_by_language(sp, segments)`가 span마다 `for seg in segments`로 N개를 모두 보고 시간 조건으로 건너뛴다. `segments`는 556행에서 (start, end)로 정렬되어 있다. 코드 전환이 잦은 긴 파일에서 Ls·N이 커진다. → `relabel_spans`에서 세그먼트의 `starts`와 end의 누적 최댓값을 한 번 만들고, span마다 `bisect_right(pmax, span.start_sec)`부터 `bisect_left(starts, span.end_sec)`까지만 같은 순서로 훑는다.
- **효과와 무손실 근거**: Ls = 50, N = 5,000이면 25만 회 반복(수십 ms)이 O(N + Ls·log N + W)로 준다. span이 1-3개인 보통 파일에서는 차이가 없다. (정적 추정) / 건너뛰는 세그먼트는 기존 조건(`seg.end_sec <= span.start_sec or seg.start_sec >= span.end_sec`)으로 이미 `continue`되던 것이고, 남는 세그먼트의 누적 순서는 같다.

#### STB-14 · text/numbers.py의 호출별 재작업: 실패하는 import 재시도, `ja_digit_groups`의 span × token 탐색, 글자마다 `unicodedata.name`
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 other · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/text/numbers.py:124-130; src/audioanalizer/text/numbers.py:156; src/audioanalizer/text/numbers.py:326-329; src/audioanalizer/text/numbers.py:475-493`
- **내용**: `available()`은 `digit_groups` 호출마다 `import text_to_num`을 시도하고, 패키지가 없으면 매번 import 탐색이 실패로 끝난다. `ja_digit_groups`는 span마다 `max(k for k in range(len(tokens)) if starts[k] <= a)`와 `min(...)`으로 token 전체를 훑는다. `foreign_letters`는 글자마다 `unicodedata.name(ch).split(" ")[0]`을 계산한다. → `available()`의 결과를 module 전역에 한 번 저장한다. `ja_digit_groups`는 `bisect_right(starts, a) - 1`과 `bisect_left(ends, b)`를 쓴다. `_script`에 `functools.lru_cache(maxsize=None)`를 붙인다.
- **효과와 무손실 근거**: transcript당 µs에서 수백 µs다. digit 경로(configs/finetuned.yaml)와 script 검사에서만 돌며 측정 필요다. (측정 필요) / `starts`와 `ends`는 엄격 증가이므로 bisect가 같은 index를 준다. 나머지는 같은 값을 재사용한다.

#### STB-15 · 세그먼트와 단어마다 반복되는 작은 재계산: `Route.label`의 dict 생성, `_whisper_segments`의 이중 `strip`과 이중 `t(w.start)`
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 data-structure · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:287-292; src/audioanalizer/pipeline/stages/stt.py:809; src/audioanalizer/pipeline/stages/stt.py:1367; src/audioanalizer/pipeline/stages/stt.py:2333-2343`
- **내용**: `Route.label`은 호출마다 prefix dict를 새로 만들고 `_accept`와 `_accept_timed`가 세그먼트마다 부른다. `_whisper_segments`의 comprehension은 단어마다 `w.text.strip()`을 두 번, `t(w.start)`를 두 번 계산한다. → prefix dict를 module 상수로 옮긴다. `_accept`는 loop 밖에서 `label = route.label`을 한 번 구한다. `_whisper_segments`는 일반 loop로 바꿔 `text = w.text.strip()`과 `s = t(w.start)`를 한 번씩 계산한 뒤 `end_sec=max(s, t(w.end))`를 쓴다.
- **효과와 무손실 근거**: 단어당 약 0.3-0.5 µs, 세그먼트당 약 0.2 µs다. 회의 전체로 1 ms 미만이다. (정적 추정) / 같은 순수 식의 값을 한 번 계산해 다시 쓴다.

#### STA-08 · 검출 때 얻은 언어 순위를 chunk별로 보관해 veto와 무언어 decode의 `_language_probs`를 다시 돌지 않는다
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:902-913; src/audioanalizer/pipeline/stages/stt.py:929-933; src/audioanalizer/pipeline/stages/stt.py:1005-1006; src/audioanalizer/pipeline/stages/stt.py:2042-2058; src/audioanalizer/pipeline/stages/stt_models.py:1582-1593; src/audioanalizer/pipeline/stages/stt_models.py:1803-1812`
- **내용**: `_detect_unknown`이 검출한 chunk가 합쳐지지 않고 같은 Whisper 가중치로 가면, `_whisper_chunk`의 `forced_language_veto`가 같은 clip에 `detect_language`를 다시 부른다. encoder는 보관 encoding으로 건너뛰지만 decoder 1 step과 softmax, `.cpu()` 동기는 다시 한다(clip당 251 ms 중 encoder 약 220 ms를 뺀 약 30 ms [R73]). 930행 주석과 달리 `chunk.language`가 검출 언어로 정해진 chunk도 veto가 다시 검출하며, 그 결과는 `str(top) == language`로 항상 None이다. → `_Pass`에 `ranked: dict[tuple[float, float], tuple]`를 두고 `_detect_unknown`의 두 루프에서 `(lang, prob, probs)`를 `(start_sec, end_sec)`로 기록한다. coalesce 뒤 552행과 같이 남은 chunk의 키만 남긴다. `forced_language_veto`에 `detected=` 인자를 주어, route가 검출기와 같은 모델일 때 보관된 값으로 같은 판정식을 평가한다. `language is None`인 검출 chunk도 같은 값에서 언어와 확률을 얻는다.
- **효과와 무손실 근거**: 재사용 1회당 약 30 ms이다. quick 회의는 2회이므로 약 0.06 s이다(R69: 같은 clip의 forced-language check 2회). 언어 ID가 Whisper에 맡겨진 구성에서는 Whisper chunk 수 × 30 ms이다. (로그에서 유도) / 같은 가중치, 같은 encoder 출력, 같은 kernel의 결과를 다시 쓴다(R67, R69와 같은 논거). 키는 chunk 구간이고 합쳐진 chunk는 구간이 달라 재사용되지 않는다.

#### STA-15 · `_words_by_language`가 span마다 모든 segment를 훑는다: O(Sp·N)
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 algorithmic-complexity · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:2087-2104; src/audioanalizer/pipeline/stages/stt.py:2119-2120; src/audioanalizer/pipeline/stages/stt.py:1937-1948`
- **내용**: `relabel_spans`는 언어 span마다 `_words_by_language(sp, segments)`를 부르고, 이 함수는 모든 segment에 대해 `canonical_lang`과 구간 검사를 한다. `span_language`도 piece마다 모든 span을 돈다(O(P·Sp)). → `segments`는 556행에서 시작 시각순으로 정렬되어 있으므로 시작 시각 배열에 `bisect`로 `seg.start_sec >= span.end_sec`인 지점에서 멈춘다. 앞쪽은 끝 시각의 누적 최댓값 배열로 `span.start_sec` 이전에 모두 끝난 접두부를 건너뛴다. 남은 segment는 오늘과 같은 순서로 같은 식을 계산한다.
- **효과와 무손실 근거**: 100분 파일에서 N ≈ 2000, Sp ≈ 50이면 약 10만 회 × 1 µs ≈ 0.1 s가 수 ms로 준다(가정). 단일 언어 파일(Sp가 한 자리)에서는 0에 가깝다. (정적 추정) / 건너뛰는 segment는 2093행의 조건으로 오늘도 `continue`되는 것들뿐이다. 남은 segment의 누적 순서가 같으므로 `counts`의 float 합도 같다.

#### STA-13 · `combine_opinions`의 합산 순서와 dict 순서가 문자열 hash seed에 의존한다 (결정성)
- **등급**: 영향 C · 정확성 E2 · 공수 XS · 우선순위 P3 · 분류 correctness-bug · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:1737-1743; src/audioanalizer/pipeline/stages/stt.py:1680; src/audioanalizer/pipeline/stages/stt.py:1768-1769; src/audioanalizer/pipeline/stages/stt.py:1733`
- **내용**: `langs = set(a) | set(b)`를 순회해 `raw`를 만들고 `z = sum(raw.values())`로 정규화한다. 문자열 set의 순회 순서는 process마다 달라질 수 있으므로(PYTHONHASHSEED), z의 부동소수 합산 순서와 `chunk.posterior`의 키 순서가 실행마다 달라질 수 있다. 이 값은 `v / z >= _DETECTION_FLOOR`, `Route.takes`의 합, `_evidence_agrees`의 0.3 비교로 들어간다. `_geometric_pool(..., set(acc))`와 `_span_choice`의 `sorted(file_langs - {span}, ...)`도 같다. → `langs = dict.fromkeys([*a, *b])`로 삽입 순서를 쓴다. `_geometric_pool`에는 `set(acc)` 대신 `acc`의 키 순서를 넘긴다. `_span_choice`의 정렬 키를 `(-heard.get(lang, 0.0), lang)`으로 한다.
- **효과와 무손실 근거**: 속도 이득은 없다. 경계에 걸린 chunk의 route가 실행마다 달라질 가능성(값 차이 1 ulp 수준이라 확률은 극히 낮다)을 없앤다. (정적 추정) / 합산 순서가 하나로 고정되므로 결과는 오늘 가능한 실행 중 하나와 같다. 달라질 수 있는 것은 z의 마지막 비트뿐이고, 뒤집힐 수 있는 판정은 `_DETECTION_FLOOR`, 0.8 질량, 0.3 겹침 비교에서 값이 경계와 1 ulp 이내일 때뿐이다.

#### STB-08 · `combine_opinions`와 `_geometric_pool`의 합산 순서와 dict 순서가 str hash 순서를 따른다 (process마다 다를 수 있음)
- **등급**: 영향 C · 정확성 E2 · 공수 XS · 우선순위 P3 · 분류 correctness-bug · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:1737-1743; src/audioanalizer/pipeline/stages/stt.py:1680; src/audioanalizer/pipeline/stages/stt.py:1768-1783; src/audioanalizer/pipeline/stages/stt.py:1733`
- **내용**: `langs = set(a) | set(b)`를 그대로 순회해 `raw`를 만들고 `z = sum(raw.values())`로 정규화한다. src에는 PYTHONHASHSEED 설정이 없어 str 집합의 순회 순서가 process마다 달라질 수 있다. 그러면 `z`와 posterior 값이 1 ulp 수준에서, posterior dict의 순서(`_top_language`의 동률 처리, `Route.takes`의 합산 순서)가 run마다 달라질 수 있다. → `for k in sorted(langs)`로 순회한다. `_geometric_pool`에는 `set(acc)` 대신 `list(acc)`(삽입 순)를 넘긴다. `_span_choice`의 정렬 key는 `(-heard.get(lang, 0.0), lang)`으로 바꾼다.
- **효과와 무손실 근거**: 시간 이득은 없다. 문턱(0.8 − 1e-9, 0.3, 0.5, 1e-3)의 knife-edge와 동률에서 run 간 차이가 날 가능성을 없앤다. (정적 추정) / 기존의 임의 순서 중 하나로 고정하는 것이라 posterior가 최대 1 ulp 다를 수 있다. posterior는 출력 field가 아니고, 뒤집힐 수 있는 것은 위 문턱의 등호 경계와 완전 동률뿐이다.

#### STB-07 · `_check_labels`와 `_redecode_minority`가 route를 label로 찾아, label이 같은 두 route(Whisper tier와 catch-all, Qwen pt tier와 일반 Qwen)의 초 집계가 엉뚱한 route에 기록된다
- **등급**: 영향 C · 정확성 E3 · 공수 S · 우선순위 P3 · 분류 correctness-bug · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:1265; src/audioanalizer/pipeline/stages/stt.py:1276-1284; src/audioanalizer/pipeline/stages/stt.py:1307; src/audioanalizer/pipeline/stages/stt.py:1337-1344; src/audioanalizer/pipeline/stages/stt.py:287-292`
- **내용**: `routes = {r.label: r for r in state.used}`는 label이 같은 route 중 마지막 것만 남긴다. `Route.label`은 kind와 model만으로 만들어지므로 기본 tier의 Whisper(es, de, it, ja)와 catch-all Whisper가 충돌한다. tier 세그먼트의 라벨이 바뀌면 `used.get(seg.language) - sec`가 catch-all의 dict에서 계산되어, 옛 언어의 초가 줄지 않거나 다른 route의 잔여 초가 통째로 `pop`된다. → 차감을 label이 같은 모든 route에 대해 수행한다. `state.used`에서 그 label의 route들을 삽입 순으로 돌며 해당 언어를 가진 dict에서 `sec`를 소진할 때까지 뺀다. `_report_models`는 (kind, model)로 합산하므로 합계가 정확해진다.
- **효과와 무손실 근거**: 시간 이득은 없다. `pipeline_info.stt_models[].languages`, `pipeline_info.stt`, `stt_model_used`의 집계가 바로잡힌다. (정적 추정) / 충돌이 있는 파일에서 모델별 언어 목록과 초 집계가 바뀔 수 있는 의도된 수정이다. 충돌이 없는 파일의 출력은 같다.

#### STA-09 · 버려지는 Whisper decode에도 단어 timing(median filter + DTW)을 계산한다
- **등급**: 영향 C · 정확성 E0 · 공수 M · 우선순위 P3 · 분류 redundant-work · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:1042-1058; src/audioanalizer/pipeline/stages/stt.py:2304-2321; src/audioanalizer/pipeline/stages/stt.py:782-789; src/audioanalizer/pipeline/stages/stt_models.py:1677-1687`
- **내용**: `_finish`는 최선의 시도에 대해 항상 `align_words`를 실행한다(호출당 13.1 ms, ja에서 21.6 ms [R84]). 지는 대안 decode의 단어, `m < need`로 버려지는 part들의 단어, 대안이 이길 때의 첫 decode의 단어는 쓰이지 않는다. → `transcribe`에 단어 계산을 미루는 방식을 추가하여 `WhisperTranscript`가 `best.tokens`, `best.weights`, `token_probs`를 들고 있다가 채택이 정해진 뒤 `align_words`를 실행하게 한다. `_whisper_chunk`는 1048-1050행의 비교 뒤 이긴 쪽만, `_redecode_sparse`는 788행의 `m < need` 검사 뒤 채택된 part만 단어를 만든다. `strip_whisper_fillers`와 `whisper_digits`는 단어를 만든 뒤 적용한다.
- **효과와 무손실 근거**: 버려지는 decode 하나당 약 10-20 ms이다. quick 회의는 4-6회로 약 0.05-0.1 s이고, 대안 decode가 30회인 세션(R116)은 약 0.4-0.6 s이다. (로그에서 유도) / 같은 `align_words`를 같은 입력으로 나중에 부르거나 부르지 않을 뿐이다. 버려지는 결과의 단어는 어느 판정에도 쓰이지 않는다.

### 6.7.5 조건부 후보 (E3: 출력이 바뀔 수 있어 A/B 규칙으로 동등 이상이 증명될 때만)

#### LGP-06 · LGP-02로 생긴 여유에 Granite 4-row step을 넣는다 (E3, A/B 필수)
- **등급**: 영향 A · 정확성 E3 · 공수 S · 우선순위 X · 분류 gpu-inference · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:461-484,489-495,646-652; src/audioanalizer/pipeline/stages/stt.py:605-614,2200-2209`
- **현재 동작**: Granite row 수는 160 MiB budget으로 3에 묶여 있다. R102는 4 row를 headroom 부족으로만 기각했다. ALIGN 64 기준 sweep(R101)은 3 rows 17.3 s / 4771 MB, 4 rows 16.2 s / 4859 MB다(+88 MB, -6.4 %).
- **제안**: LGP-02가 채택되어 피크가 약 120 MB 내려간 뒤 `ROW_BUDGET`을 4 row가 들어가는 값(30 s chunk 기준 1 row 대비 +195 MiB 이상)으로 올린 arm을 만든다. 캠페인의 A/B 규칙(ASR set <= +0.10, 회의 <= +0.30, 피크 CUDA 증가 없음)으로 판정한다.
- **기대 효과**: 상한은 Granite batch 11.95 s x 6.4 %(R101 sweep 17.3 → 16.2 s) = 약 0.76 s이다. `_row_cap`은 byte 기준(stt_models.py:479-484)이라 30 s보다 짧은 chunk는 이미 4 row 이상일 수 있어 실제 이득은 이보다 작을 수 있다. 피크는 +88 MB(4771 → 4859 MB)다. (분석가 원추정: quick meeting의 Granite batch 11.95 s x 6.4 % = 약 0.75 s다. Granite 비중이 큰 fleurs_en_us와 ls_other도 같은 비율이다. 피크는 +88 - 120 MB로 현행 이하가 된다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: batch 구성이 바뀌어 batched kernel의 반올림이 달라진다. R102 sweep에서 4 rows 텍스트는 14/14 같았지만 평균 log-prob 차이가 최대 1.0e-2였고, suite에서는 3 rows에서도 3개 텍스트의 표기가 바뀌었다. 출력이 변할 수 있음을 분명히 한다.
- **잃을 수 있는 것**: 텍스트 표기와 avg_logprob이 변하고 그에 따른 sparse 판정이 뒤집힐 수 있다. LGP-02 없이 적용하면 피크 규칙을 넘는다. mix_de처럼 여유가 가장 작은 item에서 확인해야 한다.
- **검증 방법**: quick suite A/B(WER / cpWER, 피크 CUDA, wall)와 opt-llm-sweep-g 재실행(3 rows 대 4 rows, 상주 모델 해제 상태).
- **선행 기록**: R101, R102, R105, R107 (headroom이 유일한 기각 사유) (검증: 기각 이력 있으나 새 각도)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 가능 · 판정 조건부(E3). 수치는 R101, R102와 맞는다. 832 positions x 80 KB = 65 MiB/row이므로 4 row는 +195 MiB다. R102가 4 row를 뺀 이유는 headroom이다. LGP-02 없이는 fleurs_en_us가 4804 + 88 = 4892 MB로 한도(4661 x 1.05 = 4894 MB)에 2 MB 차이로 걸리고, LGP-02의 -120 MB는 여기서 확인 불가다. 출력은 바뀐다. 4 row의 mean log-prob 차이는 최대 1.0e-2였고 suite에서는 3 row로도 3개 텍스트의 표기가 바뀌었다. sparse 판정이 뒤집힐 수 있다. `ROW_BUDGET`을 올리면 짧은 chunk의 row 수도 함께 늘어 sweep(1-4 row)이 다루지 않은 구성이 생긴다. 따라서 row 상한을 4로 명시해야 한다. LGP-02를 채택하고 측정한 뒤 A/B 규칙(WER, cpWER, 피크 CUDA 증가 없음)으로만 판정한다. 먼저 item별 group의 row 수 분포를 기록한다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 조건부(E3) · 손실 확실. 독립 추정: sweep(R101, ALIGN 64, 30 s chunk 14개)에서 3 rows 17.3 s → 4 rows 16.2 s = -6.4 %다. quick meeting의 Granite batch 11.95 s x 6.4 % = 0.76 s가 상한이고, 640 positions 이하의 step은 이미 4 row 이상이라 실제는 그 이하다. fleurs_en_us와 ls_other는 Granite decode 시간이 따로 기록되지 않아 확인 불가다(각 0.5 s 이하로 추정). quick suite 합계는 약 1-2 s(307 s의 0.3-0.6 %)다. 피크 CUDA는 단독으로 +88 MB(4771 → 4859 MB)다. 수치는 registry와 맞지만 범위가 좁다. `_row_cap`은 1 + ROW_BUDGET // (length x 80 KB)라서(stt_models.py:479-484) 3 row로 묶이는 것은 704-1024 positions의 step뿐이고 640 positions 이하는 이미 4 row 이상이다(그런 길이가 실제로 나오는지는 `llm_max_new_tokens`를 읽지 않아 확인 불가). ROW_BUDGET을 195 MiB 이상으로 올리면 짧은 step은 5 row 이상이 되어 sweep(1-4 row)이 다루지 않은 구성이 생기고 BATCH_AHEAD 12가 나누어떨어지지 않는다. 그래서 budget과 별도로 row 상한 4를 명시해야 한다. 출력 변화는 측정된 사실이므로 loss를 certain으로 둔다. 4 row에서 mean log-prob 차이가 최대 1.0e-2(3 row의 2.3배)로 rule (1)의 rel 1e-6을 넘고, 3 row로도 suite에서 3개 텍스트의 표기가 바뀌었다. 토큰 하나가 바뀌면 sparse 판정, 정렬기 word time, segment 분할, sentiment까지 번질 수 있다(R120의 mix_de 사례). WER / cpWER이 나빠지는지는 possible 수준이다. 메모리는 단독으로 피크 +88 MB다. fleurs_en_us가 4804 → 4892 MB로 한도 4661 x 1.05 = 4894 MB에 2 MB 차이(측정 잡음 안)라서 R102의 기각 사유가 그대로 살아 있고 6 GB 카드에서 spill 위험이 있다. 전제인 LGP-02의 -120 MB는 여기서 확인 불가다. LGP-02를 채택하고 item별 피크를 실측한 뒤, row 상한 4를 둔 arm을 A/B 규칙(WER / cpWER, 피크 CUDA 증가 없음, churn 보고)으로만 판정하고, 그 전에는 계획에 넣지 않는다. sparse 재디코드의 `_llm_parts` batch도 같은 budget을 쓰므로 그 구간의 피크도 함께 잰다.

### 6.7.6 기각 · 중복

- **LME-13 · 더 작은 모델로 넘어가는 전환에서 empty_cache가 필요한지 잰다: 해제 6회에 0.92 s** (`src/audioanalizer/pipeline/stages/stt.py:859-867; src/audioanalizer/pipeline/stages/stt.py:1199-1202; src/audioanalizer/pipeline/stages/speaker_stt.py:432-436`): 먼저 해제마다 gc.collect, empty_cache, 다음 로드의 할당 시간을 따로 잰다. empty_cache와 재할당이 지배적이면 다음 모델이 방금 내린 모델보다 작은 전환(Qwen -> Whisper, Whisper -> aligner, aligner -> DiCoW)에서만 empty_cache를 다음 로드가 끝난 뒤로 미루는 변형을 시험한다. 더 큰 모델 앞의 empty_cache는 그대로 둔다. **기각 사유**: 검증 탈락. 현행 동작과 3.5 표의 수치(198 -> 4094, 218 -> 3172, 258 -> 2012, 258 -> 1880)는 맞고 출력은 E0다. 그러나 낡은 cache를 load 뒤까지 두면 reserved가 낡은 block과 새 가중치의 합에서 재사용분만 뺀 값까지 오른다: Qwen -> Whisper는 4094 + 약 2950 MB로 6 GB를 넘어 shared memory로 넘칠 수 있고, Whisper -> aligner는 3172 + 약 1750 MB로 회의 피크 4836 MB의 +5 %(5078 MB)를 넘을 수 있다. 재사용률은 tensor 크기 분포에 달려 있어 정적으로는 확인 불가다. aligner -> DiCoW(약 3.9 GB)만 피크 아래다. 선례도 같은 방향이다: R21은 load 중 0.7 s의 일시 피크 CUDA 상승으로 기각됐고, R68은 '피크 메모리 불변'을 조건으로 채택됐고, R119는 ASR 모델의 잔여 cache 옆에서 aligner가 실패한 기록이다. 같은 시간을 LGP-11이 메모리 위험 없이 겨냥하므로 변경으로서는 기각하고, release를 삭제 / gc / empty_cache로 나눠 재는 측정만 LGP-11의 첫 단계로 넘긴다.
- **LCP-08 · DiCoW load 를 aligner 의 alignment 구간 옆에서 미리 시작한다 (aligner 1750 + DiCoW 1543 MB 동시 상주)** (`src/audioanalizer/pipeline/stages/stt.py:553-560,1150-1210,1287-1305; src/audioanalizer/pipeline/stages/speaker_stt.py:286-298,402-429,448-458`): aligner 구간이 시작될 때 thread 에서 `SpeakerStt._load` 를 미리 부른다. 조건은 셋이다. (1) speaker_stt 의 진입 조건 중 diarization 만으로 정해지는 것(화자 수, 화자 전환율)이 참이다. (2) 이번 run 에서 `_redecode_minority` 가 모델을 load 하지 않는다. (3) main 은 alignment 호출마다 `_dtypelock.LOCK` 을 쥔다. speaker_stt 는 이미 load 된 모델을 key 로 재사용한다. **기각 사유**: 검증 탈락. speaker_stt의 진입 조건 중 언어 비율(415-421)과 제안의 조건 (2)는 aligner가 시작될 때 정할 수 없다. `minority_runs`와 비율은 정렬로 쪼개진 segment와 두 번째 `_check_labels`(557-558) 뒤의 label에 달려 있다. 따라서 헛 preload가 구조적으로 생기고 그 파일은 release와 경합만큼 느려진다('어떤 항목도 느려지지 않는다'는 규칙 위반이며 guard로 없앨 수 없다). `_redecode_minority`가 Whisper(2944 MB)를 올리면 DiCoW(1543-1576 MB)와 합쳐 decode 활성 메모리까지 4.8 GB peak를 넘길 수 있어 먼저 해제해야 한다. STT가 도중에 실패하면(STAGE_FAILED) speaker_stt가 건너뛰어져 DiCoW가 tail 내내 GPU에 남는다. dtype은 main이 alignment마다 LOCK을 쥐면 지켜지지만(R19) 그만큼 구성이 직렬화된다. 이득이 불확실하고(R142, R37의 선례) 손실이 구조적이므로 기각한다.
- **LGP-08 · 3 chunk를 위해 Qwen3-ASR을 올렸다 내린다: 작은 route를 이미 로드될 모델로 넘기는 임계 (E3)** (`src/audioanalizer/pipeline/stages/stt.py:579-597,658-662; src/audioanalizer/pipeline/stages/stt.py:1839-1845; src/audioanalizer/config.py:91-97`): 출력이 바뀌는 제안이다. route queue의 총 speech가 임계 초 미만이고 그 chunk를 뒤에 로드될 route(catch-all Whisper)가 받을 수 있으면 `_pass_on`과 같은 경로로 넘기는 config 키를 둔다. 기본값은 꺼 두고 A/B 통과 뒤에만 켠다. **기각 사유**: 검증 탈락. 현재 동작의 수치는 R111과 예산표로 확인된다. `candidate_routes`(1839-1845)가 뒤의 catch-all을 후보에 넣으므로 구현은 가능하다. 그러나 이득 산식에 Whisper 쪽 비용이 빠져 있다. 넣으면 chunk 3개에서는 이득이 없고 chunk 1-2개일 때만 최대 약 1 s가 남는다. 출력은 확실히 바뀐다: 텍스트, 단어 시간의 출처(forced aligner 대신 DTW), `state.rates` 기준, 한국어와 중국어 구간의 정확도이다. R114는 속도를 위해 언어를 다른 모델로 옮기는 것을 정확도 근거로 배제했다. 다시 보려면 먼저 그 3 chunk의 길이와 posterior, 그리고 Whisper로 decode했을 때의 호출 수를 기록해야 한다.
- **STA-02 · 검출용 Whisper의 load를 pyannote의 GPU 실행 동안 미리 한다 (필요가 증명될 때만)** (`src/audioanalizer/pipeline/stages/stt.py:480-508,531-549,818-852,893-898; src/audioanalizer/pipeline/runner.py:139-142; src/audioanalizer/_dtypelock.py:20-22`): runner의 `_LOAD_AT`과 같은 방식으로, diarization 자체 실행이 시작될 때(언어 ID와 pyannote load가 끝난 뒤) `Stt.preload(ctx)`를 부른다. preload는 `plan_chunks`의 앞부분(영역 병합, `split_long_region`, `piece_posterior`, `with_prior`, `Route.takes`)만 diarization 없이 계산한다. `checking`이 참이고 자기 창을 가진 piece 중 첫 수용 route가 `routes[-1]`인 것이 하나라도 있으면 스레드에서 `FRONT_LOADS` 아래 `M.Whisper.load`를 실행해 `self._models[key]`에 넣고, `_load`는 그 스레드를 join한다. 조건이 거짓이면 아무것도 하지 않는다. **기각 사유**: 검증 탈락. `Stt.prefetch`가 import만 하고 load가 896행에서 직렬로 일어난다는 사실은 맞다. 그러나 그 import가 FRONT_LOADS 뒤, 곧 pyannote의 GPU 실행 옆에서 돌도록 이미 배치되어 있어(docstring 483-486) 제안한 창은 비어 있지 않다(import의 정확한 종료 시각은 registry 본문을 읽지 못해 확인 불가). 더 큰 문제는 R19의 제약이다. Whisper 구성 중에는 process 전역 default dtype이 float16이 되고 `_dtypelock`은 구성만 덮으므로(_dtypelock.py:20-22), 옆에서 도는 pyannote 추론이 dtype 없이 만드는 tensor(torchaudio의 mel bank 등)가 float16이 되어 diarization 출력이 바뀔 수 있다. pyannote 실행 전체를 LOCK으로 감싸면 구성이 직렬화되어 겹침이 사라진다. 조건 판단이 틀려 검출이 돌지 않으면 preload한 Whisper가 `_idle`에 잡히지 않은 채 Granite와 함께 올라가 6 GB 카드를 넘길 위험도 있다. 이득이 없고 E3 위험만 남으므로 기각한다.

- LGP-04 · catch-all Whisper chunk를 idle detection Whisper로 먼저 decode하고 sparse 판정과 accept만 route 차례로 미룬다 → **STA-03**에 병합(같은 변경).
- STB-02 · catch-all Whisper 청크를 감지 직후 idle Whisper로 먼저 decode하고 sparse 검사만 제자리로 미룬다 (R115의 새 각도: 두 번째 Whisper load 제거) → **STA-03**에 병합(같은 변경).
- STA-04 · `_speaker_at`이 piece마다 diarization segment 전체를 훑는다: O(P·D) → **STB-03**에 병합(같은 변경).
- STA-07 · `_inherit_posteriors`가 창 없는 piece마다 `known` 전체를 훑는다: O(P_unk·P_known) → **STB-03**에 병합(같은 변경).

## 6.8 STT 모델 래퍼 (stt_models.py)

### 6.8.1 알고리즘 분석

**[SMW] STT 모델: Whisper 계열 (Whisper large-v3 · DiCoW)**

**SMW: Whisper 계열 (stt_models.py 973-2295, speaker_stt.Dicow 269-359)**

**구조.** `Whisper`는 30 s 이하 clip 하나를 (1) log-mel feature와 encoder, (2) temperature ladder의 generate, (3) teacher-forced `_score` 한 번, (4) `align_words`(정규화, median filter, DTW)로 처리한다. `Dicow`는 `_encode_many`만 바꾸고(FDDT, STNO mask) 나머지는 같은 코드를 쓴다.

**feature / encoder.** `_features`(1703-1713)는 clip마다 30 s로 padding된 [1,128,3000] feature를 만든다. 비용은 clip 길이와 무관하게 일정하다(7.3 ms/clip, R70). `_features_ahead`는 다음 clip의 feature를 이 thread나 worker thread에서 미리 만든다. `_encode`(1761-1774)는 마지막 clip의 encoder output을 기억하고 `np.array_equal`로 대조한다. encoder는 clip당 약 220 ms(R73)로 고정이다. 호출 수는 검출 clip 수 L + Whisper chunk 수 C에서 재사용분을 뺀 값이다. 시간은 O(L + C), 메모리는 kept encoding 3.7 MB/개이다.

**detect_language.** `_language_probs`(1803-1812)는 `<|startoftranscript|>` 한 토큰의 decoder forward(`use_cache=False`)와 언어 토큰 softmax이다. 호출당 host→device 2회(`ids`, `idx`), device→host 1회이다. forward 안에서 decoder 32층의 cross-attention K/V projection(1500 frame, GEMM 64개)이 매번 계산된다.

**generate.** `_generate_many`(1831-1889)는 호출마다 kwargs, `BaseModelOutput`, context manager를 새로 만든다. `_WhisperGraph.active`(1377-1452)는 호출마다 `model.forward`, `_prepare_static_cache`, decoder 각 층의 `encoder_attn.forward`를 바꿔 끼운다. 첫 forward(prompt)는 실제 forward이고 `_cross_attention`(1196-1201)이 K/V를 `step.cross`에 쓴다. 이후 한 토큰 step은 `_WhisperStep.replay`의 graph replay이다. beam 5의 step은 GPU 약 16-17 ms(R94)이고 host 쪽은 `ids.copy_`, replay, reorder graph replay(R81), generate의 stop-check sync 1회이다. `begin`(1258-1269)은 호출마다 self-attention static cache 전체(5행 x 448 위치 x 64 tensor, 약 367 MB)를 0으로 채운다. suppress mask 2개는 generate 호출마다 `torch.isin`으로 다시 만들어진다(211-256). 비용은 생성 토큰 수 n에 선형이다. fallback ladder(2024-2047)가 최대 6배, 다른 언어 재decode가 2배를 곱한다.

**_score.** (1932-1970) prompt + init + tokens + eot의 teacher-forced forward 한 번이다. O(n) 위치 x 32층에 K/V projection GEMM 64개가 고정으로 더해진다. host→device 2회(`ids`, `targets`), device→host 최대 4회(`logp.mean`, `no_speech`, `token_probs`, `weights`)이다. eager에서는 모든 attempt가 alignment head weight [10, n+5, F]를 float32로 host에 내린다. DiCoW는 window마다 score pass와 timing pass를 따로 돈다(1667, 1680).

**word timing.** `align_words`(2207-2271)는 float64 [H, R, F] 배열에서 정규화와 표준화(임시 배열 4-5개), `median_filter`(GPU의 unfold + median, 16 MiB 조각), `dtw`(2101-2150)를 수행한다. DTW는 n+m회의 numpy 반복(각 n+1 원소 이하)이고 원소 수 O(n·m), 메모리 O((n+m)·n)이다. 호출당 13.1 ms이다(R84).

**transcribe_many / DiCoW.** encoder와 temperature 0 decode만 batch(8)이고 fallback, score, timing, DTW는 clip별 직렬이다. DiCoW decoder는 4층이라 step의 GPU 시간이 작고, loop는 host 쪽(logits processor, sync)에 묶인다고 추정한다.

**모델 수명.** `Whisper.load`(1555-1569)는 load마다 processor와 모델 골격을 새로 만든다. 첫 route가 다른 모델인 파일은 Whisper를 두 번 load한다(R117).

**초선형 항.** run 변수(T, C, W)에 대한 초선형 항은 이 unit에 없다. 모든 비용이 chunk 수에 선형이고, chunk당 상수(30 s padding encoder, 448 길이 static cache, K/V 재계산)와 ladder 배수가 지배한다. `_take_ahead`의 선형 탐색은 batch 크기(8 이하)로 묶여 있다.

**[SML] STT 모델: 음성 LLM (Granite · Qwen3-ASR) · 정렬기 · 로더**

**SML: speech LLM, forced aligner, loader (stt_models.py, _fastload.py, _dtypelock.py)**

**로더 (`_from_pretrained` 135-148, `_fastload`, `_dtypelock`).** 각 `load`는 processor를 `from_pretrained`로 만들고(701, 857, 1562, 2316) 모델을 `device_map` + `_fastload.engaged`로 올린다. 비용은 O(가중치 바이트)와 transformers의 고정 부분(R26: WeightTransform 0.90 s, processor 0.24 s, meta build 0.20 s)이다. 영어 회의 한 run에 약 6회 load한다(Whisper 2회). `_fastload._read`(283-326)는 tensor마다 16 MiB 조각을 thread당 pinned buffer 2개로 번갈아 읽는다. pinned 메모리는 4 thread x 2 x 16 MiB = 128 MiB이고 process 수명 동안 남는다. `_dtypelock`은 construction만 직렬화한다(가중치 읽기는 잠금 밖).

**`_GraphGreedy` / `_GraphStep` (333-635).** prompt마다 `generate(max_new_tokens=1)`로 prefill한다(eager, O(n x layers), 직렬). 그 뒤 static cache 위의 captured step을 token마다 한 번 replay한다. cache 길이는 Lc = ceil64(n + max_new_tokens)이고 `llm_max_new_tokens` 기본은 448(config.py:222)이라, 30 s chunk에서 Granite 832, Qwen3-ASR 896 position이다. 메모리는 rows x Lc x (Granite 80 KB, Qwen 112 KB)이고 `ROW_BUDGET` 160 MiB가 Granite를 3행으로 묶는다. step 하나는 가중치 한 번 읽기(약 10 ms) + O(Lc) attention이다. host는 step마다 sync 1회(`bool(live.any())`)와 clone 2회를 한다. group의 step 수는 max_i(t_i)라서 먼저 끝난 행은 pad로 계속 계산된다: 낭비 Σ(max - t_i) 행-step. step 하나를 capture하는 데 eager step 3회(warm-up 2 + capture 1)가 든다. 길이가 모자라면 전부 해제하고 다시 capture한다(`_step` 521-544). `next_group`은 O(group 크기), `_rows`는 O(rows x steps)다. run당 호출은 Granite chunk 수 + sparse part 수 + Qwen chunk 수다.

**Granite / Qwen3-ASR wrapper (687-963).** clip마다 chat template 렌더, feature 추출, 토큰화를 다시 한다. Granite `transcribe_many`는 12 clip의 입력을 전부 device에 올린 뒤 decode한다(780-786). Qwen3-ASR은 `BATCH_AHEAD = 1`이라 항상 1행 `decode` 경로다: `_GraphStep.load`가 prefill cache를 gather로 한 번 더 복사한다(389-392). 후처리는 `tok.decode` / `processor.decode(return_format="parsed")`로 O(token)이다.

**Aligner (2300-2444).** segment당 `prepare_forced_aligner_inputs`(약 8 ms) + forward 1회(79-108 ms, 길이 무관) + `decode_forced_alignment`(약 1 ms): O(N_llm) 호출이다. forward가 왜 길이에 무관한지는 코드만으로 확정할 수 없다(open question). `words_from_alignment`는 O(len(text) + W)이나 `_find_item`(2434)이 단어마다 정규식을 새로 compile한다: 서로 다른 단어가 Python `re` 캐시(512)를 넘는 긴 파일에서 W에 비례하는 compile 비용이 생긴다. `merge_into_units`(일본어)는 보통 O(items)이고, 어느 unit에도 안 맞는 item마다 남은 unit 전체를 훑어 최악 O(items x units)다. stt.py `_align_untimed`(1150-1202)는 aligner 언어인 segment가 하나도 없어도 aligner를 load하고 해제한다.

**Whisper 쪽(이 lens 밖, 읽기만).** `dtw`는 O(tokens x frames)를 anti-diagonal로, `_split_on_unicode`는 token마다 `decode` 1회, `strip_whisper_fillers`는 filler가 있을 때만 `joined +=`로 O(W^2) 문자 복사(W <= 약 100)다. `_language_probs`는 호출마다 index tensor를 다시 만든다.

**비용 집중과 초선형 항.** T에 대해 지배적인 초선형 항은 이 unit에 없다. 시간은 (1) Granite replay(행-step 수 x 약 10-20 ms), (2) prompt당 직렬 prefill(R105 기준 chunk당 약 0.3 s), (3) load당 고정 비용, (4) aligner 호출당 약 0.1 s에 모인다. peak CUDA(fleurs_en_us 4804 MB)는 Granite 가중치 4412 + 3행 cache 약 205 + 한 prompt prefill 약 91 MB의 합으로 설명된다(편집 산술). 그래서 cache 길이가 직접적인 지렛대다.

### 6.8.2 후보 요약표

| ID | 제목 | 상태 | 영향 | 정확성 | 공수 | 우선순위 | 기대 효과 |
|---|---|---|---|---|---|---|---|
| SML-05 | _fastload.CHUNK_BYTES 16 MiB -> 4 MiB (pinned 메모리 128 -> 32 MiB, 속도는 opt-fl2에서 noise 수준) | 채택 후보 | A | E0 | XS | P0 | pinned buffer 128 -> 32 MiB로 첫 GPU load 이후 RSS가 96 MiB 줄어드는 것은 확실하다. peak RAM 반영은 항목마다 다르다: R16에서 buffer를 넣었을 때 mix_de는 +127 MB, meeting은 +… |
| SML-04 | aligner를 정렬 대상 segment가 처음 나올 때 load한다 (대상 언어가 없으면 load 1.38 s와 해제를 건너뛴다) | 채택 후보 | A | E0 | S | P0 | aligner 비대상 언어만 있는 파일에서 aligner load 0.7-1.4 s(R25의 run 안 plain timer 0.68 s, R122의 1.38 s)가 없어진다. quick suite 6개 항목은 모두 대상 언어라 0이고, 해제 쪽 g… |
| SML-01 | _GraphGreedy step cache를 n + max_new_tokens(448) 대신 n + 예산 G로 잡고, 넘칠 때만 상태를 옮겨 키운다 (Grani… | 채택 후보 | A | E1 | M | P0 | 30 s chunk 3행에서 (832-576) x 81,920 B x 3 = 62.9 MB(G=192), G=256이면 47.2 MB이다. 짧은 발화 4행 step(640 -> 384)은 83.9 MB까지 줄어든다. 속도 0.15-0.3 s는 R10… |
| SMW-01 | `_score`가 generate prefill이 `step.cross`에 써 둔 cross-attention K/V를 다시 계산한다 (pass당 GEMM 64… | 채택 후보 | A | E1 | M | P0 | K/V GEMM 64개는 약 315 GFLOP로 encoder(약 2.26 TFLOP, 220 ms)의 14 %이고 pass당 15-30 ms이다. `_score` 단가 59 ms(fleurs_ja 2.20 s / 37회) 안에 들어간다. fleur… |
| SMW-02 | beam step과 sampling step이 같은 clip의 cross K/V를 각자 246 MB씩 들고, 같은 encoding의 generate마다 pref… | 채택 후보 | A | E1 | M | P0 | cross K/V 한 벌은 64 x [1,20,1500,64] fp16 = 246 MB로 맞다. beam step과 sampling step이 공존하는 구간이 peak인 항목(Whisper만 도는 fleurs_ja 4166 MB가 유력, 측정 필요)… |
| SMW-09 | suppress-token mask를 generate 호출마다 `torch.isin`으로 다시 만든다: 호출 간 cache | 채택 후보 | B | E1 | XS | P1 | generate 호출당 isin 2회(약 2.1 ms + 시작 mask 소량)이다. meeting은 Whisper generate 23회 + DiCoW 4 batch와 fallback으로 약 0.06 s, fleurs_ja는 80-100회로 약 0.… |
| LGP-10 | 같은 repo의 WhisperProcessor를 load마다 다시 만든다 (회의당 2회, minority redecode 시 3회) | 채택 후보 | B | E1 | S | P1 | R26의 0.24 s는 `_fastload` 이전 cProfile 값이다. tokenizer parse가 대부분 Rust 쪽이라 profiler 팽창이 작다고 보면 plain으로 재load당 0.1-0.2 s이다(추정, 미측정). meeting, f… |
| LGP-13 | `_trim_cuda_cache`가 batch마다 캐시를 비워 같은 shape의 다음 batch가 다시 할당한다 (비용 미측정) | 채택 후보 | B | E0 | S | P1 | 측정값이 없다. 간접 상한: `Stt._release`(gc + empty_cache)가 6회 0.92 s이고 gen2 수집이 회당 약 0.04 s이므로, 모델 전체를 비우는 empty_cache도 0.1 s 안팎이다. 1-2 GB cache의 tr… |
| SMW-12 | beam 순서가 그대로인 step에서도 self-attention cache reorder graph를 replay한다 | 채택 후보 | B | E0 | S | P1 | meeting의 beam step 약 690개의 reorder replay 합은 약 0.9 s(R81의 0.89-2.44 ms)가 상한이다. 항등 비율 p에서 0.9p s를 벌고 비항등 step마다 추가 sync 0.05-0.15 ms를 낸다: p … |
| SML-08 | _GraphStep capture의 warm-up 2 step을 버리는 계산 대신 실제 decode의 첫 step들로 쓴다 | 채택 후보 | B | E1 | M | P2 | 60-70 ms는 generate 경유 token 시간(docstring)이고 직접 step()의 eager 시간과 _GraphStep.__init__ 시간은 측정된 적이 없다. capture당 2 x (eager 30-60 ms - replay 약… |
| SMW-03 | DiCoW의 timestamp decode에서 transformers의 timestamp logits processor가 step마다 행별 Python loop… | 채택 후보 | B | E1 | M | P2 | DiCoW 4 batch 7.02 s에서 encoder 5.08-5.20 s를 빼면 1.8-1.9 s이고, score/timing pass 64회와 DTW 약 1.0 s를 빼면 generate 몫은 약 0.8 s이다. processor가 그중 1/4… |
| SML-06 | 두 번째 Whisper load를 from_pretrained 없이, 남겨 둔 module 골격에 _fastload._read로 가중치만 다시 채운다 | 채택 후보 | B | E1 | L | P2 | 두 번째 Whisper load 1.06-1.22 s에서 읽기 바닥 0.69 s(opt-fl4b)를 빼면 상한 0.37-0.53 s이고 대입과 대기를 빼면 0.3-0.45 s이다. 첫 route가 Whisper가 아닌 항목(meeting, ls_ot… |
| SMW-07 | 두 번째 Whisper load가 processor와 모델 골격을 처음부터 다시 만든다: 골격을 남기고 weight만 다시 읽는 park/unpark | 채택 후보 | B | E1 | L | P2 | 두 번째 Whisper load의 plain wall은 1.06-1.22 s이고 같은 2.87 GiB를 4 thread readinto로 읽는 바닥이 0.69 s(R24)이므로 상한은 0.37-0.53 s이다. header parse, tensor … |
| SML-10 | _find_item의 단어별 정규식 compile을 token key 캐시로 없앤다 | 채택 후보 | C | E0 | XS | P2 | 첫 등장 단어의 compile은 캐시로도 남는다. quick meeting은 수 ms이고, 100분 회의는 서로 다른 token 약 2,000-2,500개에 512개 FIFO 재miss 1,500-2,500회 x 약 0.1 ms로 0.15-0.25 … |
| SML-09 | 모델 해제의 무조건 gc.collect()를 CUDA 할당량 확인 뒤 필요할 때만 부른다 | 채택 후보 | C | E0 | S | P2 | runner.py:62-66의 opt-gc-n18c 기록상 gc.freeze 뒤 STT 시작 이후의 모든 collection이 합쳐 0.29 s이므로 release 6회의 gc 몫은 그보다 작다(추정 0.1-0.18 s). 0.92 s의 대부분은 남… |
| SMW-11 | router의 Whisper route는 다음 chunk의 feature를 미리 만들지 않는다 (검출과 DiCoW만 ahead) | 채택 후보 | C | E0 | S | P2 | R94의 '44 of 61'은 검출 encode를 포함한 수로 보인다(확인 불가). 검출 8.2 s / 0.25 s = 약 33회를 빼면 route의 실제 encode는 약 11회이다. 따라서 fleurs_ja 상한은 11 x 7-21 ms = 0.… |
| SML-12 | _GraphStep.load의 prefill cache gather 복사와 load_row의 행마다 반복되는 cumulative_length.fill_을 없앤다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 단독 decode당 gather 56-80회 x 약 30 us = 약 2-3 ms. fleurs_ko_kr 16 decode에서 약 40 ms, quick meeting에서 수십 ms다(정적 추정). |
| SML-15 | 호출마다 다시 만드는 상수들: qwen_language_code의 dict, _language_probs의 index tensor, Granite chat te… | 채택 후보(검증 미완) | C | E0 | XS | P2 | quick meeting에서 합계 수 ms(35 x 작은 H2D 복사 2회 약 3 ms + 렌더 약 20회 x 0.1-1 ms). keywords가 수백-2,000개면 렌더 절약이 clip당 수 ms로 커진다. |
| SML-16 | _greedy_decoder의 생성 실패가 generate fallback으로 가지 않고 chunk 실패로 번진다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 속도 이득은 없다. config에 `audio_token_id`가 없거나 eos와 pad가 모두 없는 checkpoint(fine-tune 산출물 등)에서 chunk 실패 대신 정상 decode가 된다. |
| SMW-14 | 실패한 attempt의 alignment weight가 ladder가 끝날 때까지 host에 남는다 (attempt당 최대 27 MB) | 채택 후보(검증 미완) | C | E0 | XS | P2 | 전부 실패하는 ladder에서 host RAM이 최대 4-5 x 27 MB = 110-135 MB 줄어든다(448 token 기준). 보통 길이에서는 수 MB이다. 이 순간이 peak RAM인지는 측정 필요하다. 시간 이득은 없다. |
| SMW-15 | ladder에서 앞선 attempt와 같은 token이 나오면 `_score`를 다시 돈다 | 채택 후보(검증 미완) | C | E1 | XS | P2 | 중복 attempt당 pass 한 번(large-v3에서 약 60 ms: fleurs_ja 37회 2.20 s)이다. 중복 빈도는 측정 필요하다. fallback이 있는 clip에서만 생긴다. |
| SMW-16 | `align_words`가 버릴 행(앞 3개, 마지막 1개)까지 median filter에 넣는다 | 채택 후보(검증 미완) | C | E1 | XS | P2 | 호출당 3.4 ms x 4/R이다. R = 25-70에서 0.2-0.5 ms, meeting의 약 45회로 0.01-0.02 s이다. |
| SMW-17 | `dtw`가 skewed 비용 배열을 `np.meshgrid`와 fancy index로 채운다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 측정 필요. scatter와 meshgrid가 DTW 6.3 ms 중 1 ms 안팎이라고 보면 meeting의 약 45회에서 0.03-0.05 s이다. 448 token의 임시 배열 약 16 MB가 없어진다. |
| SMW-18 | `_score`가 device→host를 최대 4번 따로 하고, timestamped attempt에서는 버릴 token_probs를 계산한다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 호출당 sync 2-3회와 작은 kernel 몇 개로 0.2-0.4 ms이다. meeting 83회로 0.02-0.03 s이다. 측정 필요. |
| SMW-20 | (lens 밖) `_find_item`이 aligner 단어마다 정규식을 새로 compile한다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | compile 한 번을 50-100 µs로 보면 cache miss가 줄어든 만큼이다. meeting(aligner 단어 약 700개)에서 0.05 s 이하, 100분 회의에서 최대 1 s 안팎이다. 측정 필요. |
| SML-13 | replay 루프의 step당 clone 2회와 live 확인을 graph 안 buffer 쓰기로 옮긴다 | 채택 후보(검증 미완) | C | E0 | S | P2 | step당 작은 kernel 3-4개의 GPU 시간(각 약 10 us)과 launch: 2,000 step에서 약 0.05-0.1 s 이하. R106에 따르면 루프가 GPU-bound라 그 이상은 기대할 수 없다. |
| SML-14 | Granite transcribe_many가 12 clip의 device 입력을 decode 끝까지 쥐지 않게 group 단위로 만든다 | 채택 후보(검증 미완) | C | E0 | S | P2 | 측정 필요: clip당 feature 크기가 1-2 MB(30 s, fp32 추정)면 peak에서 8-9 clip분 약 8-18 MB다. |
| SMW-13 | `_WhisperStep.begin`이 generate 호출마다 self-attention static cache 전체(약 367 MB)를 0으로 채운다 | 채택 후보(검증 미완) | C | E0 | S | P2 | beam generate 호출당 GPU memset 367 MB가 약 50 MB(60 token 기준)로 줄어든다. 약 1.5-2.5 ms로 추정한다. meeting은 약 14회로 0.02-0.04 s, fleurs_ja는 0.1-0.15 s이다. … |
| SMW-19 | graph wrapper가 호출마다, step마다 같은 것을 다시 만든다 (cross closure 32개, 출력 객체, layer 검사) | 채택 후보(검증 미완) | C | E0 | S | P2 | step당 수십 µs, generate 호출당 0.1-0.2 ms이다. Whisper의 beam loop는 GPU에 묶여 있어(R88) 이득이 거의 없다. host에 묶인 DiCoW loop에서 0.01-0.02 s 수준이다. 주로 코드 정리이다. |
| SML-11 | decode_rows 호출 안의 가장 긴 prompt로 step 길이를 한 번에 잡아 중간 재capture를 피한다 | 채택 후보(검증 미완) | C | E1 | M | P3 | 측정 필요: 피한 재capture 1회당 약 0.2-0.3 s(eager step 3회 추정). run당 재capture 횟수가 기록에 없다. 회의처럼 첫 group에 30 s chunk가 있으면 0이다. |
| SML-03 | SML-01로 줄어든 cache 메모리로 Granite 4행 step을 같은 CUDA 예산 안에서 돌린다 | 조건부(E3) | A | E3 | S | X | R102 sweep의 3행 17.4 s 대 4행 16.4 s(-5.7 %)를 meeting의 Granite batch 11.95 s에 적용하면 약 0.6-0.7 s이다. FLEURS/LibriSpeech 같은 짧은 발화는 오늘도 cap이 4행(640… |
| SML-02 | batched step에서 먼저 끝난 행에 다음 prompt를 채워 넣는다 (group의 step 수가 최장 행에 묶이는 낭비 제거) | 조건부(E3) | A | E3 | L | X | 절약은 group의 step 수(Σ max_g 대 Σ t_i / 행 수)에서 나온다. replay 약 8.2 s(11.95 s - chunk당 0.31 s x 12)의 20 %가 상한 약 1.6 s이고, 여유 position 제약과 route 끝의 … |
| SMW-06 | [E3] sampling attempt가 모두 seed 0으로 시작해 temperature 사이의 sample이 강하게 상관된다 | 조건부(E3) | C | E3 | XS | X | 측정 없이는 부호를 알 수 없다. ladder가 한 단계 일찍 끝나면 decode 1회(약 1.3-1.5 s)를 벌지만 반대로 늘 수도 있고, meeting의 9.14 s 호출은 언어가 틀린 decode라 seed와 무관하게 여섯 번 모두 실패할 가… |
| SMW-04 | [E3] Whisper chunk 2개를 묶은 beam search: step 하나만 유지하고 self-attention cache를 줄여 R87의 +1.2 G… | 기각 | A | E3 | L | - | fleurs_ja의 generate 26.5 s에는 sampling fallback(1행)과 sparse redecode가 들어 있어 묶을 수 있는 것은 같은 언어의 연속 chunk의 temperature 0 decode뿐이다. 그 몫을 12-15 … |
| SMW-05 | [E3] 깊은 fallback ladder의 남은 temperature를 beam step의 5행으로 한 번에 sampling한다 | 기각 | A | E3 | L | - | 9.14 s 호출의 분해(beam 1회 대 sampling 5회, 1행 sampling step 시간, sample별 길이)는 기록에 없다. 5행 decode는 max(행 길이) x 약 17 ms라서 T=1.0 행이 448 token까지 가면 약 7… |
| SMW-10 | [E3] DiCoW의 window별 score pass와 timing pass(64회)를 batch의 두 forward로 묶는다 | 기각 | B | E3 | M | - | meeting의 `_score` 83회 1.73 s 가운데 Whisper 몫은 약 19회 x 59 ms(fleurs_ja 단가) = 1.1 s이므로 DiCoW 64회는 약 0.6 s(호출당 약 10 ms)이다. 8회로 묶으면 0.4-0.5 s(spe… |
| SML-07 | Whisper processor를 run 안에서 재사용한다 (두 번째 Whisper load의 WhisperProcessor.from_pretrained 제거) | 중복 | B | E1 | XS | - | Whisper 재load당 plain 0.1-0.2 s(R26의 cProfile 0.24 s가 상한)이다. LGP-10과 같은 절감이므로 더해지지 않는다. |
| SMW-08 | `WhisperProcessor.from_pretrained`가 같은 repo에 대해 load마다 반복된다 (R26: 0.24 s) | 중복 | B | E1 | S | - | Whisper 재load당 plain 0.1-0.2 s(R26의 cProfile 0.24 s가 상한)로 LGP-10과 같은 몫이다. Dicow 쪽 이득은 0이다. DiCoW는 다른 repo를 run당 한 번만 load하고, 보관분은 STT stage… |

상태별: 채택 후보 16, 채택 후보(검증 미완) 14, 조건부(E3) 3, 기각 3, 중복 2 (합계 38)

### 6.8.3 채택 후보 상세 (영향 S · A · B)

#### SML-05 · _fastload.CHUNK_BYTES 16 MiB -> 4 MiB (pinned 메모리 128 -> 32 MiB, 속도는 opt-fl2에서 noise 수준)
- **등급**: 영향 A · 정확성 E0 · 공수 XS · 우선순위 P0 · 분류 memory-ram · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/_fastload.py:40-42; src/audioanalizer/_fastload.py:270-280; src/audioanalizer/_fastload.py:304-320`
- **현재 동작**: `_thread_buffers`가 loading thread마다 16 MiB pinned buffer 2개를 만든다: 4 thread x 2 x 16 MiB = 128 MiB. torch가 해제된 pinned block을 계속 쥐고 있어 process 수명 내내 RSS에 남는다. R16은 mix_de의 peak RAM +127 MB를 이 buffer로 설명한다. R17의 opt-fl2는 4 MB 조각이 16 MB와 같은 속도임을 쟀다(다섯 load 7.25 대 7.13 s, 두 round 합 14.38 대 14.47 s, "Chunk size: noise").
- **제안**: `CHUNK_BYTES = 4 << 20`으로 바꾼다(절충안 8 MiB). 읽는 바이트, 순서, 목적지는 그대로다. 채택 전에 opt-fl2 bench를 3 round 이상 다시 돌려 다섯 load 합이 16 MiB보다 느리지 않은지 확인한다.
- **기대 효과**: pinned buffer 128 -> 32 MiB로 첫 GPU load 이후 RSS가 96 MiB 줄어드는 것은 확실하다. peak RAM 반영은 항목마다 다르다: R16에서 buffer를 넣었을 때 mix_de는 +127 MB, meeting은 +8 MB였으므로 mix_de는 약 -96 MB(1.9 %), meeting은 0에 가까울 수 있다. 속도는 R17 opt-fl2에서 다섯 load 합 7.13(16 MB) 대 7.25 s(4 MB), 두 round 합 14.47 대 14.38 s로 부호가 갈리는 noise이다. (분석가 원추정: pinned 128 -> 32 MiB: 모든 GPU run의 RSS에서 96 MiB(8 MiB면 64 MiB). peak RAM 2263-5289 MB의 약 2-4 %다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 같은 파일 바이트를 같은 tensor 위치에 복사한다: 조각 크기만 다르다. tests/test_fastload.py의 bit 비교가 그대로 적용된다.
- **잃을 수 있는 것**: 조각 수가 4배라 `readinto`와 `copy_` 호출이 늘어난다(정적 추정으로 run당 +0.1 s 안팎). opt-fl2에서는 noise 안이었지만 명목상 느려질 수 있으므로 재측정에서 느리면 8 MiB 또는 현행 유지다. peak RAM이 pinned buffer가 생기기 전 시점에 찍히는 항목에서는 이득이 없다.
- **검증 방법**: tests/test_fastload.py를 CHUNK_BYTES 4 MiB로 통과시킨다. MSI에서 opt-fl2 형식의 다섯 모델 load 3 round(4 / 8 / 16 MiB)와 quick suite A/B의 peak RAM과 wall을 잰다.
- **선행 기록**: R16, R17 (조각 크기는 속도 지렛대로서만 기각됨: "noise"; 메모리 관점은 기록에 없다) (검증: 기각 이력 있으나 새 각도)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 코드와 R16/R17의 수치가 finding과 일치한다(4 thread x 2 x 16 MiB, ruled-out 목록의 'chunk size 4 or 64 MB: noise'는 속도 관점만 기각했다). 출력은 같은 바이트를 같은 위치에 쓰므로 E0이고 tests/test_fastload.py:159가 이미 CHUNK_BYTES=1000으로 여러 조각 경로를 bit 비교한다. 남는 위험은 속도뿐이다: R17 round 2에서 4 MB는 Whisper +0.06 s, aligner +0.13 s, DiCoW +0.02 s로 다섯 중 셋이 명목상 느렸고, cold(page cache 밖) 첫 load는 한 번도 재지 않았다. guard: 4/8/16 MiB를 순서를 바꿔 3 round 이상, cold와 warm 모두 재서 어느 load도 느리지 않을 때만 채택하고, quick suite A/B로 peak RAM과 wall을 확인한다. peak RAM이 load 구간 밖에서 찍히는 항목에서만 96 MiB가 그대로 peak에 반영된다는 점을 계획에 적어야 한다.
- **2차 의견(손실 사냥·레드팀)**: 성립 · 가드 조건부 허용 · 손실 없을 것으로 예상(테스트 필요). 독립 추정: pinned buffer 8개(loading thread 4 x 2) x (16 - 4) MiB = 96 MiB(100.7 MB)의 RSS가 줄어든다. peak 대비로는 100.7 / 5289 = 1.9 %(meeting)에서 100.7 / 2263 = 4.4 %(fleurs_ko)이나, peak 시점에 buffer가 잡혀 있는 항목에서만 반영된다(R16: buffer 도입 때 mix_de +127 MB, meeting +8 MB). 속도는 R17 round 2에서 다섯 load 7.13 -> 7.25 s(+0.12 s, 그중 aligner 1.31 -> 1.44 s), 두 round 합은 14.47 -> 14.38 s(-0.09 s)로 부호가 갈리므로 0 +- 0.1 s로 본다. 8 MiB면 64 MiB이다. 읽는 바이트, 순서, 목적지가 같으므로 출력은 E0이고(_fastload.py:304-320), 남는 손실 후보는 속도 하나뿐이다. 가장 강한 반론은 '느리지 않다'가 증명되지 않았다는 점이다: 측정은 2 round뿐이고 부호가 갈리며, round 2에서 aligner는 +0.13 s(+10 %)였다. Whisper의 13.1 MB tensor(1280 x 5120 fp16)는 1조각에서 4조각이 되어 Event.synchronize / readinto / copy_ 횟수가 3-4배가 되고, cold page cache와 run 안에서 겹치는 load(AST와 laya preload)는 4 MiB로 잰 적이 없다. guard: 4 / 8 / 16 MiB를 순서를 바꿔 3 round 이상, cold와 warm 모두, load별로 느리지 않을 때만 채택하고 quick suite A/B로 peak RAM과 wall을 본다. 실제 CHUNK_BYTES에서 3조각 이상에 걸치는 tensor의 CUDA bit 비교 test를 더하고 40-41행 주석(128 MB)을 고친다. 확인 불가: loading thread가 끝난 뒤 torch가 pinned block을 계속 쥐는지와 empty_cache가 그것을 놓는지는 torch 내부라 여기서 볼 수 없었다(MSI에서 host memory 통계나 RSS로 확인). 어느 쪽이든 작은 조각이 더 나빠지지는 않는다. dtype lock, prefetch, gc freeze와 충돌은 없다.

#### SML-04 · aligner를 정렬 대상 segment가 처음 나올 때 load한다 (대상 언어가 없으면 load 1.38 s와 해제를 건너뛴다)
- **등급**: 영향 A · 정확성 E0 · 공수 S · 우선순위 P0 · 분류 model-lifecycle · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:1158-1210; src/audioanalizer/pipeline/stages/stt.py:812-813; src/audioanalizer/config.py:93-96; src/audioanalizer/pipeline/stages/stt_models.py:70`
- **현재 동작**: `_align_untimed`는 `state.untimed`가 비어 있지 않으면 곧바로 `M.QwenAligner.load`를 부른다(stt.py:1163-1171). 그런데 aligner는 `seg.language in M.ALIGNER_LANGUAGES`(11개 언어)인 segment에만 쓰인다(1179). Qwen3-ASR의 30개 언어 중 19개(ar, hi, th, vi, tr 등)는 대상이 아니므로, 그런 segment만 있는 파일은 load 약 1.38 s [R122]와 `gc.collect()` + `empty_cache`(1201-1202)를 쓰고 한 번도 정렬하지 않는다.
- **제안**: `_check_labels`(1160-1161) 뒤에 `any(seg.language in M.ALIGNER_LANGUAGES for seg in state.untimed)`를 먼저 계산하고, 참일 때만 load한다. 거짓이면 load와 unload 블록을 건너뛰되 경고 문구(1204-1206)가 오늘과 같도록 '다루지 않는다' 분기를 그대로 탄다. unload 블록의 `gc.collect()`도 실제로 지운 key가 있을 때만 부른다.
- **기대 효과**: aligner 비대상 언어만 있는 파일에서 aligner load 0.7-1.4 s(R25의 run 안 plain timer 0.68 s, R122의 1.38 s)가 없어진다. quick suite 6개 항목은 모두 대상 언어라 0이고, 해제 쪽 gc/empty_cache는 guard로 남기므로 이득에 넣지 않는다. (분석가 원추정: 해당 파일에서 aligner load 1.38 s + 해제 약 0.15 s(0.92 s / 6회 [R42]) = 약 1.5 s. quick suite 6개 항목(en, ja, ko, de)은 모두 대상 언어라 이득이 0이다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 쓰이지 않는 모델을 load하지 않을 뿐이라 segment, 단어, 시간은 같은 연산의 같은 결과다.
- **잃을 수 있는 것**: 가중치가 없어서 load가 실패하는 설치에서, 대상 segment가 없을 때 경고 문구가 'unavailable'에서 'does not cover'로 바뀐다(출력 warning 필드 변화: 그 경우만). 기본 routing이 비대상 언어를 Qwen3-ASR로 보내지 않으면 적용되는 파일이 없다(open question).
- **검증 방법**: test_stt_router.py에 fake aligner로 '대상 언어 segment 없음 -> load 호출 0회, segment와 경고 동일' 시험을 넣는다. FLEURS의 비대상 언어 한 파일에서 `_align_untimed` timer를 본다.
- **선행 기록**: R122 (aligner의 load 1.381 s가 기록됨; 조건부 load는 기록에 없다) (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 가능 · 판정 가드 조건부 유지. finding의 open question은 코드로 닫힌다: 기본 tier에 언어 제한 없는 qwen3-asr가 있고(config.py:95, stt.py:331-336) speech LLM segment는 언어와 무관하게 state.untimed로 가므로(stt.py:812-813) ar, hi, th, vi, tr 등 19개 언어 파일은 지금 aligner를 load만 하고 쓰지 않는다. 술어를 1179행의 조건과 같은 식으로, _check_labels 뒤에 계산하면 정상 설치에서는 segment, 단어, 경고가 같다. 손실 시나리오는 하나다: aligner 가중치가 없는 설치에서 대상 segment가 없는 파일의 STT_NO_WORD_TIMINGS 사유 문구가 'unavailable (...)'에서 'does not cover ...'로 바뀐다. 이것은 load를 시도하지 않고는 재현할 수 없으므로 소유자의 승인이 필요한 출력 변화로 명시해야 한다. guard: 1198-1202의 gc.collect와 empty_cache는 조건 없이 그대로 둔다(메모리 상태 동일). fake aligner로 'load 0회, segment와 경고 동일' test와 대상/비대상 혼합 파일 test를 넣는다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 가능. 독립 추정: untimed segment가 전부 aligner 비대상 언어(Qwen3-ASR 언어 중 ALIGNER_LANGUAGES 11개 밖의 19개와 tl)인 파일에서 aligner load 1.31-1.45 s(R17 단독 1.31, R16 1.45-1.46, run 안 1.38 s)를 건너뛴다. gc.collect와 empty_cache는 유지해야 하므로 finding의 0.15 s는 이득에서 뺀다: 약 1.3-1.4 s이다. quick suite 6개 항목과 en / fr / de / es / pt / ja / ko 파일은 0 s이다. cold page cache에서는 1.75 GB 읽기도 빠지지만 측정값이 없다. 적용 대상은 실제로 있다: 기본 tier의 언어 제한 없는 qwen3-asr(config.py:95, stt.py:331-336)가 30개 언어를 받고, Whisper segment는 대상 언어일 때만 untimed에 들어가므로(stt.py:2358-2361) 술어가 거짓이면 남는 것은 전부 speech LLM segment이다. 손실 1: aligner 가중치가 없는 설치에서 대상 segment가 없는 파일의 STT_NO_WORD_TIMINGS 사유가 'unavailable (...)'에서 'does not cover ...'로 바뀐다. 그 파일에서는 설치 문제가 보고되지 않게 되며, load를 시도하지 않고는 같은 문구를 만들 수 없으므로 소유자의 승인이 필요한 출력 변화이다. 손실 2: finding의 'gc.collect를 조건부로'는 받아들일 수 없다. 바로 뒤에 _redecode_minority가 Whisper를, speaker_stt가 DiCoW를 load하므로 1201-1202행을 건너뛰면 마지막 route의 reserved block이 남아 6 GB 카드의 reserved peak가 오를 수 있다: 두 호출은 조건 없이 둔다. 술어는 _check_labels(언어 label을 바꾼다) 뒤에 계산하고, 1204-1206행이 오늘과 같은 문장을 내도록 loaded 값을 맞춰야 한다(그대로 두면 'stt.aligner is none'이 나온다). test: FakeAligner(test_stt_router.py:99)로 load 0회와 segment, 경고 동일, 대상 / 비대상 혼합 파일, 가중치 없는 두 경우를 넣는다. aligner 가중치 파일의 prefetch 여부는 확인하지 못했다(있다면 I/O만 남고 손실은 없다).

#### SML-01 · _GraphGreedy step cache를 n + max_new_tokens(448) 대신 n + 예산 G로 잡고, 넘칠 때만 상태를 옮겨 키운다 (Granite 3행에서 peak CUDA 약 47-63 MB 감소)
- **등급**: 영향 A · 정확성 E1 · 공수 M · 우선순위 P0 · 분류 memory-vram · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:562, 596 (n + max_new_tokens), 479-503, 521-544; src/audioanalizer/config.py:222`
- **현재 동작**: `decode`(562)와 `_decode_group`(596)이 `self._step(torch, b, n + max_new_tokens)`로 static cache를 처음부터 최대 길이로 잡는다. `llm_max_new_tokens` 기본이 448이라 30 s chunk는 Granite 832, Qwen3-ASR 896 position이다 [R101]. 실제 생성은 chunk당 평균 약 105 token(1897 token / 18 chunk [R105])이므로 448 중 약 3/4은 mask된 채 매 step의 attention에 들어간다. Granite 3행 cache 3 x 832 x 81,920 B = 약 205 MB가 suite 최고 CUDA peak 구간(fleurs_en_us 4804 MB, ls_other 4797 MB)에 잡혀 있다.
- **제안**: step 길이를 `_aligned(n + min(max_new_tokens, G))`로 잡는다(G=192면 Granite 576 position). replay 루프에서 G-1 step 뒤에도 `live`가 남으면 (a) `tok/pos/live/wpos/mask`와 각 layer `keys/values[:, :, :w]`를 host로 내리고 (b) 그 step을 `self.steps`에서 pop해 해제한 뒤 (c) 길이 `_aligned(n + max_new_tokens)`의 step을 새로 capture하고 (d) 상태를 복사해 넣고 이어 간다(warm-up이 쓴 값은 지금의 `load`처럼 전부 덮어쓴다). `next_group`과 `_row_cap`의 행 수 판단은 step에 따로 기록한 '가상 길이'(오늘의 `_aligned(n + max_new_tokens)` 이력 최댓값)로 계속 해서 group 구성을 오늘과 같게 둔다.
- **기대 효과**: 30 s chunk 3행에서 (832-576) x 81,920 B x 3 = 62.9 MB(G=192), G=256이면 47.2 MB이다. 짧은 발화 4행 step(640 -> 384)은 83.9 MB까지 줄어든다. 속도 0.15-0.3 s는 R101의 noise 수준 차이에서 나온 것이라 0으로 본다. (분석가 원추정: Granite 3행: (832 - 576) x 81,920 B x 3 = 62.9 MB(G=192), G=256이면 47.2 MB가 Granite 구간 peak에서 빠진다. Qwen3-ASR 1행은 256 x 112 KB = 약 29 MB다. 속도는 R101의 비율(길이 -19 %에 0.6-1.2 %)로 Granite decode 14.8 s의 1-2 %, 약 0.15-0.3 s다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: prompt 배치가 같고 cache 길이만 다를 때 token과 log-probability가 bit 단위로 같다는 것이 832 대 1024, 1-4행, 두 모델에서 측정되었다 [R101]. 상태 이전은 값 복사다. 576 대 832와 성장 경로는 시험으로 증명해야 한다.
- **잃을 수 있는 것**: G를 넘는 decode(대개 반복 loop)가 나온 파일은 모델당 한 번 capture(eager step 3회, 0.2-0.3 s 추정)와 host 왕복이 더 들어 그만큼 느려진다. 성장 순간 host RAM이 rows x w x 80 KB(최대 약 140 MB) 일시 증가한다. R99의 '새 capture 전에 옛 step 해제' 순서를 지켜야 한다. peak CUDA 수치가 reserved 기준이면 감소폭이 다를 수 있다.
- **검증 방법**: test_stt.py:1414-1488 형식의 tiny random Qwen3 float64 CUDA 시험에 G 미만 decode와 G 초과(성장) decode를 넣어 token과 log-prob이 지금 코드와 bit 동일한지 본다. MSI에서 align_cmp.py식 14 chunk 비교, quick suite의 peak CUDA, `n_tokens >= G` 빈도를 잰다.
- **선행 기록**: R100, R101, R102 (ALIGN 64는 채택됨; cache 길이를 max_new_tokens에서 떼어내는 것은 기록에 없다) (검증: 일부 선행)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 가능 · 판정 가드 조건부 유지. 코드와 산술은 맞다. peak가 Granite batched 구간에 있다는 것은 R102(fleurs_en 4661 -> 4804)로 뒷받침되나 peak 시점 자체는 확인 불가이다. 손실 시나리오: G를 넘는 decode가 있는 파일은 host 왕복(최대 약 141 MB의 일시 RAM)과 재capture로 0.3-0.5 s 느려지고 그 뒤 step이 길게 남아 메모리 이득도 없어진다. 30 s의 빽빽한 발화는 150-200 token이 될 수 있어 G=192는 위험하고 G=256이 안전하다. R101은 832 대 1024만 쟀으므로 576/640 대 832의 bit 동일을 실모델 14 chunk로 먼저 증명해야 하며, 깨지면 E3으로 떨어진다. guard: 행 수 판단은 가상 길이로 유지, 옛 step 해제 뒤 capture(R99), 성장 경로의 bit 동일 test, 전체 suite에서 n_tokens >= G 빈도 측정.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 가능. 독립 추정: position당 40 layer x 2 x 8 kv head x 64 x 2 B = 81,920 B(_position_bytes, 466-475)이다. Granite 3행 30 s chunk는 (832 - 576) x 81,920 x 3 = 62.9 MB(G=192), (832 - 640) x 81,920 x 3 = 47.2 MB(G=256)가 줄고, 짧은 발화의 4행 step(row_cap(640) = 1 + 160 MiB // 52.4 MB = 4)은 4 x 256 x 81,920 = 83.9 MB(G=192)가 준다. cache는 capture, prefill, replay 내내 잡혀 있는 상수항이라 Granite 구간 peak에서 그대로 빠지지만, 그 구간이 item peak라는 근거는 fleurs_en_us와 ls_other뿐이고(R102: 4661 -> 4804, 4695 -> 4797) meeting과 mix_de는 확인 불가이다. 속도는 R101의 3행 17.4 -> 17.3 s(14 chunk, position 192개 감소)를 비례시키면 meeting 12 chunk에서 약 0.1 s로 noise 안이므로 0으로 본다. 가장 강한 반론은 G를 넘는 decode가 하나라도 있는 파일이 확실히 느려진다는 점이다. host 왕복(3행 x 576 x 81,920 B = 141.6 MB의 일시 RAM)과 재capture가 모델 load당 한 번(0.3-0.5 s 추정) 더 들고, 그 뒤에는 긴 step이 남아 그 파일의 메모리 이득도 0이 된다. 토큰 밀도상 Qwen3-ASR은 빼야 한다: FLEURS ko는 1419 token / 16 decode = 89 token(평균 12.4 s clip이면 초당 약 7.2 token)이라 30 s chunk가 약 215 token으로 G=192를 넘고, Qwen3-ASR은 suite 최고 peak item도 아니다(4330 MB). Granite에만 G=256으로 적용하고 n_tokens >= G 빈도를 먼저 재야 한다. G는 max_new_tokens - 64k여야 한다: 448과 G가 모두 64의 배수일 때만 _aligned(n + G)의 재capture 문턱이 오늘과 같고, llm_max_new_tokens가 64의 배수가 아니면 capture 횟수가 달라진다. 가드: next_group의 kept / longest와 _step의 _row_cap(540-541)은 전부 가상 길이로 판단하고, 성장 전에 _decode_group / decode의 지역 변수 step까지 지워야 하며(R99), 넘침은 host counter로 막아야 한다(replay 안의 범위 밖 쓰기는 잡히지 않는다; StaticCache가 cumulative_length를 넘길 때의 동작은 transformers 5.22.2 source로 확인해야 한다). 성장 경로에서 예외가 나면 _greedy_failed(684)가 그 모델의 graph decode를 끝까지 꺼서 generate(약 3배 느림, 반올림이 다른 출력)로 떨어지므로 성장 경로는 MSI의 실제 CUDA 시험이 필수이다(laptop에는 torch가 없어 tiny float64 시험이 돌지 않는다). 길이 불변성은 오늘의 ratchet(긴 prompt 뒤의 짧은 prompt가 긴 step에서 decode됨)이 이미 기대고 있어 E1 전망은 좋으나 576 / 640은 재지 않은 길이이므로 14 chunk bit 비교가 깨지면 E3이고 채택 불가이다.

#### SMW-01 · `_score`가 generate prefill이 `step.cross`에 써 둔 cross-attention K/V를 다시 계산한다 (pass당 GEMM 64개)
- **등급**: 영향 A · 정확성 E1 · 공수 M · 우선순위 P0 · 분류 redundant-work · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:1932-1970; src/audioanalizer/pipeline/stages/stt_models.py:1181-1209,1218-1233,1258-1269,1425-1446,1831-1889`
- **현재 동작**: `_score`는 `self.model(encoder_outputs=enc, decoder_input_ids=..., use_cache=False)`(1949-1953)를 부른다. decoder 32층의 `encoder_attn`이 1500 frame encoder output에 `k_proj`/`v_proj`를 다시 적용한다(large-v3: [1500x1280]·[1280x1280] fp16 GEMM 64개, 약 315 GFLOP). 같은 clip의 같은 값이 직전 generate의 prefill에서 `step.cross`에 이미 들어 있다(1199-1201; shape [1, heads, 1500, hd]: 1230). `_score`는 quick meeting 83회 1.73 s, fleurs_ja 37회 2.20 s이다(R82, R94).
- **제안**: `_generate_many`가 graph 경로로 입력 1개를 decode한 뒤 (step, `enc.last_hidden_state` tensor 객체)를 owner로 기록한다. `_score`는 `enc.last_hidden_state is owner`이고 `step.cross_ready`이며 `step.cross`의 첫 차원이 1일 때만, 그 pass 동안 decoder 각 층의 `encoder_attn.forward`를 `cross_for`(1425-1441)와 같은 방식으로 바꾼다. 바꾼 forward는 `_cross_attention`의 group=1 변형으로 `step.cross[attn.layer_idx]`를 읽고 eager weight를 함께 반환한다(`_head_weights` hook이 `out[1]`을 그대로 받는다). 조건이 안 맞으면 모델 자체 forward를 쓴다. DiCoW의 batch step(K/V가 8행 batch로 projection됨)에는 적용하지 않는다. `begin()`과 `forget_encoding`이 owner를 지운다.
- **기대 효과**: K/V GEMM 64개는 약 315 GFLOP로 encoder(약 2.26 TFLOP, 220 ms)의 14 %이고 pass당 15-30 ms이다. `_score` 단가 59 ms(fleurs_ja 2.20 s / 37회) 안에 들어간다. fleurs_ja는 37회로 0.55-1.1 s(0.9-1.9 %), meeting은 Whisper 몫 약 19회(83 - DiCoW 64)로 0.3-0.6 s이다. GEMM 구간의 실측은 없다. (분석가 원추정: K/V GEMM 64개는 encoder 한 번(약 2.26 TFLOP, 220 ms: R73)의 14 %이므로 약 30 ms로 환산된다. 검출의 decoder step 전체가 251 - 220 = 약 30 ms인 것과 맞는다. 보수적으로 pass당 15-30 ms이다. meeting의 Whisper score는 약 19회(83회 - DiCoW 64회)이므로 0.3-0.6 s, fleurs_ja는 37회로 0.6-1.1 s(1.0-1.9 %)이다. 측정 필요: GEMM 64개의 synchronize 구간 시간.; 근거 유형: 정적 추정)
- **무손실 근거**: `step.cross`의 K/V는 같은 `k_proj`/`v_proj`를 같은 [1,1500,1280] 입력에 적용한 결과를 `copy_`로 옮긴 값이다(1199-1201). attention은 같은 q와 같은 함수(eager 또는 sdpa interface)로 계산된다. 다른 점은 K/V의 메모리 배치(연속 buffer 대 transpose view)뿐이므로 CUDA fp16에서 bit 동일성을 test로 증명해야 한다.
- **잃을 수 있는 것**: 배치 차이로 cuBLAS가 다른 kernel 경로를 타면 bit가 달라질 수 있다. 그 경우 채택하지 않는다. owner 판정이 틀리면 다른 clip의 K/V를 읽는 오류가 되므로 tensor 객체 동일성과 `begin()` 무효화가 필수이다. 새 CUDA 할당은 없다. owner가 encoder output 3.7 MB를 참조로 잡는다.
- **검증 방법**: tiny float64 Whisper에서 재사용 on/off의 `WhisperScore`(avg_logprob, no_speech_prob, token_probs, weights)를 `np.array_equal`로 비교한다(test_stt.py:1824, 1860 계열 확장). MSI에서 opt-align의 16 clip으로 fp16 bit 비교를 하고 `_score` timer를 본다. quick suite 출력 동일성을 확인한다.
- **선행 기록**: R78(입력당 K/V 한 번), R82, R94(score pass는 OPEN). `_score`에서의 재사용은 기록에 없다. (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. `_score`가 `use_cache=False`로 모델 forward를 불러 32층의 k_proj / v_proj를 다시 계산하는 것, prefill이 `step.cross`에 [1, heads, 1500, hd]로 써 두는 것, `begin()`이 `cross_ready`를 내리는 것을 확인했다. router의 Whisper에서는 `attempt` 안에서 같은 enc의 generate 바로 뒤에 `_score`가 오므로 값이 유효하다. `transcribe_many`(DiCoW)는 `hidden[i:i+1]`이 새 tensor 객체라 identity 검사에서 자연히 빠진다. 손실 시나리오: (1) owner가 step을 강하게 참조하면 `MAX_STEPS`로 밀려난 step의 cache 약 0.6 GB가 살아남고 R99의 해제 순서 위험이 생긴다. weakref로 잡고 `graph.steps`에 살아 있는지 확인해야 한다. (2) graph 실패로 `_wgraph`가 None이 될 때 owner를 지우지 않으면 낡은 K/V를 읽는다. (3) 모델 forward가 K/V를 matmul에 넘기는 배치(.venv 미확인)와 달라 fp16 bit가 달라지면 avg_logprob -1.0, no_speech 0.6, DTW 단어 경계가 흔들린다. 그 경우 E2 이하이므로 버린다. guard: tensor identity, `cross_ready`, 첫 차원 1, enc_len과 dtype 일치, forward 교체는 finally에서 복구, 예외면 원래 forward로 그 pass를 다시 한다. test는 tiny float64뿐 아니라 MSI의 CUDA fp16에서 `WhisperScore` 전 필드(weights 포함)의 `array_equal`을 본다. 먼저 `_score` 안의 encoder_attn projection 시간을 synchronize로 잰다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 없을 것으로 예상(테스트 필요). 독립 추정: K/V GEMM 64개는 64 x 2 x 1500 x 1280^2 = 315 GFLOP로 encoder 2.26 TFLOP(220 ms)의 14 %, GPU 시간으로 15-30 ms이다. 그러나 _score pass는 kernel을 비동기로 띄우고 끝의 .cpu()에서만 기다리며, R94가 GPU idle 24 %를 바로 이 pass에 두고 있다. 32층의 CPU launch와 겹치는 만큼 wall 이득은 줄어 pass당 5-25 ms로 본다. fleurs_ja 37회 x 5-25 ms = 0.2-0.9 s(59 s의 0.3-1.6 %), meeting은 router Whisper 약 19회로 0.1-0.5 s이다. synchronize로 재기 전에는 하한을 써야 한다. 가장 강한 반론은 E1이 아직 증거가 없다는 것이다. 모델 자체 forward(transformers 5.22.2의 WhisperAttention: .venv를 볼 수 없어 확인 불가)는 projection 출력의 view를, 재사용 경로는 연속 buffer를 matmul에 넘기므로 cuBLAS의 경로(lda, stride, transpose flag)가 달라질 수 있고, 기존 test는 allclose 1e-12이지 bit 비교가 아니다(tests/test_stt.py:1884). fp16에서 한 bit라도 다르면 avg_logprob(-1.0 문턱, stt.py:1049의 대체 언어 비교), no_speech 0.6, median / DTW의 tie를 거쳐 단어 시간이 움직일 수 있으므로 E2 이하가 되고 그때는 버린다. 낡은 K/V 시나리오: owner는 (step의 weakref, tensor 객체 동일성)이어야 하고 begin(), graph 실패(1883행), forget_encoding에서 지운다. sampling step이 마지막에 돌았으면 owner는 그 step을 가리켜야 한다. seed_encoding의 새 tensor와 DiCoW의 hidden[i:i+1]은 자연히 빠진다. guard: MSI CUDA fp16에서 16 clip 이상, attention 켠 / 끈 두 경우의 WhisperScore 전 필드(weights 포함) array_equal, 바꾼 forward는 finally에서 복구, 예외면 모델 forward로 그 pass를 다시 한다. 먼저 projection 구간을 synchronize로 재고 pass당 5 ms 미만이면 코드 복잡도(규칙 8)에 비해 얻는 것이 없으므로 접는다. 새 CUDA 할당은 없고 R82 / R83(hook이 out[1]을 받는 구조)과 충돌하지 않는다.

#### SMW-02 · beam step과 sampling step이 같은 clip의 cross K/V를 각자 246 MB씩 들고, 같은 encoding의 generate마다 prefill이 K/V를 다시 쓴다
- **등급**: 영향 A · 정확성 E1 · 공수 M · 우선순위 P0 · 분류 memory-vram · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:1196-1201; src/audioanalizer/pipeline/stages/stt_models.py:1229-1233; src/audioanalizer/pipeline/stages/stt_models.py:1258-1269; src/audioanalizer/pipeline/stages/stt_models.py:1387-1402; src/audioanalizer/pipeline/stages/stt_models.py:1852-1853`
- **현재 동작**: `_WhisperStep.__init__`이 step마다 `self.cross`를 새로 할당한다(1231-1233). large-v3에서 입력 1개당 32층 x 2 x [1,20,1500,64] fp16 = 246 MB이다(R78의 0.25 GB). router의 Whisper는 beam step (5, 1500, 5)와, 첫 sampling fallback 뒤에는 (1, 1500, 1) step을 함께 유지한다(key: 1389, group: 1853). 두 step의 cross는 shape과 값이 같다. `begin()`이 호출마다 `cross_ready = False`로 돌리므로(1268) ladder의 각 attempt와 같은 encoding의 다른 언어 decode가 GEMM 64개를 다시 계산한다.
- **제안**: `_WhisperGraph`가 (rows // group, encoder 길이)별 cross buffer 묶음을 dict로 소유하고 `_WhisperStep`에 넘긴다. 같은 key의 step들은 같은 tensor를 쓰고, 나중에 capture되는 step도 같은 주소를 기록한다. 묶음에 owner(입력 1개일 때 `_generate_many`가 넘기는 `enc.last_hidden_state` 객체)를 둔다. `begin(owner)`는 `cross_ready = (owner is 묶음.owner)`로 정하고, K/V를 쓰는 prefill이 묶음.owner를 갱신한다. 묶음은 그것을 쓰는 마지막 step이 빠질 때 해제한다. 선택 확장: 강제 언어 veto의 `_language_probs`도 같은 buffer에 쓰게 한다.
- **기대 효과**: cross K/V 한 벌은 64 x [1,20,1500,64] fp16 = 246 MB로 맞다. beam step과 sampling step이 공존하는 구간이 peak인 항목(Whisper만 도는 fleurs_ja 4166 MB가 유력, 측정 필요)에서 -246 MB(5.9 %)이고, Granite 구간이 peak인 meeting, fleurs_en_us, ls_other는 0이다. 시간은 같은 encoding의 추가 generate당 GEMM 64개(15-30 ms)로 meeting 0.1-0.2 s이다. (분석가 원추정: 두 step이 공존하는 구간의 CUDA가 246 MB 줄어든다. Whisper 구간이 peak인 항목(fleurs_ja 4166 MB, mix_de 4614 MB)에서는 5-6 %에 해당한다. 어느 구간이 peak인지는 측정 필요하다. 시간은 같은 encoding의 추가 generate 1회당 15-30 ms(SMW-01의 환산)이다. meeting의 전부 실패한 호출 하나에서 0.08-0.15 s이다.; 근거 유형: 정적 추정)
- **무손실 근거**: 두 step의 prefill은 모두 `key_value_states[::g]`(1199)로 같은 [1,1500,1280] 입력에 같은 projection을 적용하므로 buffer 내용이 같다. 건너뛴 prefill 쓰기는 이미 있는 값과 같은 값을 다시 쓰는 일이다. 공유 buffer로 capture한 step이 generate와 같은 sequence와 score를 내는지 test로 증명한다.
- **잃을 수 있는 것**: owner 판정 오류는 다른 clip의 K/V로 decode하는 오류가 된다. 입력이 2개 이상인 step(DiCoW 8/7행)에는 owner 재사용을 쓰지 않는다. MAX_STEPS 축출이 다른 step이 쓰는 buffer를 해제하지 않도록 참조 수로 관리한다. owner가 encoder output을 잡으므로 route 종료 시 반드시 지운다(R90의 누수 선례).
- **검증 방법**: tiny Whisper에서 beam 3 step과 sampling step이 buffer를 공유한 채 generate와 같은 sequence, score를 내는지 본다(test_stt.py:1887 확장). MSI에서 fallback이 일어나는 clip으로 `torch.cuda.max_memory_allocated`와 token 동일성을 본다. quick suite A/B로 peak CUDA를 확인한다.
- **선행 기록**: R77(MAX_STEPS, step별 cache), R78(beam당이 아닌 입력당 K/V). step 간 공유와 호출 간 유지는 기록에 없다. (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. step마다 self.cross를 새로 할당하고(1231-1233) begin()이 호출마다 cross_ready를 내리는 것(1268), key가 (5,1500,5)와 (1,1500,1)로 갈리는 것 모두 코드와 일치한다. 두 step의 prefill은 같은 [1,1500,1280] 입력에 같은 projection을 쓰므로 E1이 타당하다. 손실 시나리오: generate는 beam용으로 encoder output을 새 tensor로 넓히므로 owner는 _generate_many가 받은 tensor로만 판정해야 하고, prefill이 중간에 실패하면 buffer에 두 clip의 K/V가 섞인 채 owner가 옛 값으로 남을 수 있다. guard: 불일치 시 begin에서 owner를 None으로 지우고 prompt forward가 끝난 뒤에만 새 owner를 적는다. seed_encoding이 만든 새 tensor는 불일치로 다시 계산하게 두고, 입력 2개 이상(DiCoW)은 재사용에서 뺀다. owner가 잡는 encoding(3.7 MB)은 forget_encoding과 route 종료에서 지운다(R90 선례). tiny Whisper test로 공유 buffer의 beam과 sampling이 generate와 같은 sequence, score를 내는지, prefill 실패 뒤 재호출이 맞는지 보고, MSI에서 fallback이 있는 clip의 max_memory_allocated와 token 동일을 확인한다. SMW-01과는 다른 변경이나 owner 장치를 같이 쓸 수 있다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 없을 것으로 예상(테스트 필요). 독립 추정: cross K/V 한 벌은 32층 x 2 x [1,20,1500,64] x 2 B = 245.8 MB이다. beam step (5,1500,5)와 sampling step (1,1500,1)이 함께 사는 Whisper 구간에서 -246 MB이다. fleurs_ja의 peak 4166 MB는 Whisper 구간으로 재구성되므로(가중치 2944 + 613 + 319 + reorder pool 약 322 = 약 4.2 GB) -5.9 %로 추정한다(측정 필요). Granite 구간이 peak인 meeting, fleurs_en_us, ls_other는 0이다. 시간: 같은 encoding의 연속 generate에서 GEMM 64개(315 GFLOP, 15-25 ms)를 생략하면 meeting 10-14회로 0.2-0.3 s, fleurs_ja 12-17회로 0.25-0.4 s이다. 두 부분으로 나눠야 한다. (A) buffer 공유만: 모든 generate의 prompt forward가 step이 읽기 전에 K/V 전부를 다시 쓰고(1196-1201행) 한 wrapper 안에서 generate가 겹치지 않으므로 낡은 값을 읽는 경로가 없다. 두 step 모두 같은 [1,1500,1280] 행에 같은 k_proj / v_proj를 적용하므로 E1이고 메모리 이득 246 MB는 전부 여기서 나온다. (B) owner가 같으면 prefill을 건너뛰는 부분만 손실 시나리오를 갖는다: prefill이 중간에 실패해 두 clip의 K/V가 섞이는 경우, graph가 꺼지거나(1883행) 새로 만들어지는 경우, seed_encoding이 새 tensor를 만드는 경우이다. generate가 beam용으로 encoder output을 새 tensor로 넓히므로 owner는 _generate_many가 active() / begin()에 직접 넘겨야 하고, 쓰기 전에 owner를 None으로 지우고 prompt forward가 성공한 뒤(1417행)에만 적으며, 입력 1개일 때만 쓰고 forget_encoding과 release에서 지운다. (B)의 이득은 0.2-0.4 s뿐이므로 (A)를 먼저 채택하고 (B)는 측정 후 따로 판단한다. buffer는 graph pool 밖의 일반 할당이고 captured graph가 그 주소를 쥐므로 MAX_STEPS 축출이 buffer를 해제하지 않도록 step이 강한 참조를 갖게 한다(R99의 해제 순서는 건드리지 않는다). test: tiny CUDA Whisper에서 buffer를 공유한 beam 3과 sampling이 generate와 같은 sequence, score를 내는지, MSI fp16에서 fallback이 있는 clip의 token과 WhisperScore 동일, max_memory_allocated를 본다.

#### SMW-09 · suppress-token mask를 generate 호출마다 `torch.isin`으로 다시 만든다: 호출 간 cache
- **등급**: 영향 B · 정확성 E1 · 공수 XS · 우선순위 P1 · 분류 caching · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:234-249 (mask), 1506 (patch 호출)`
- **현재 동작**: `mask()`는 processor instance에 mask를 cache한다(236-240). processor는 generate 호출마다 새로 만들어지므로 호출마다 `torch.arange(vocab)`과 `torch.isin`이 두 processor에서 한 번씩 돈다. R80의 측정으로 isin 한 번이 2.09 ms와 synchronizing 호출 3회이다(약 90개 token의 sort 경로). 시작 mask는 token이 적어 더 싸다.
- **제안**: module 수준의 작은 dict에 (vocab 크기, device, `tuple(tokens.tolist())`) key로 mask를 둔다. `mask()`는 instance cache가 없을 때 이 dict를 먼저 본다. key를 만드는 `.tolist()`는 호출당 한 번의 작은 전송이다. dict는 최대 8개로 묶고 모델 release 때 비운다(CUDA tensor 52 KB/개).
- **기대 효과**: generate 호출당 isin 2회(약 2.1 ms + 시작 mask 소량)이다. meeting은 Whisper generate 23회 + DiCoW 4 batch와 fallback으로 약 0.06 s, fleurs_ja는 80-100회로 약 0.2 s이다. loop 안에서는 sync가 어차피 기다릴 forward에 겹치므로 실제 절약은 isin sort 경로의 1-2 ms/회로 본다. (분석가 원추정: generate 호출당 약 2-2.5 ms이다. meeting은 약 23회로 0.05 s, fleurs_ja는 `_finish` 61회와 fallback으로 0.15-0.25 s이다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: mask는 token 집합, vocab 크기, device만의 함수이고 key가 이 셋을 모두 담는다. 반환 mask가 새로 만든 것과 `torch.equal`임을 test로 본다.
- **잃을 수 있는 것**: release 뒤에도 dict가 CUDA tensor를 잡으면 device에 잔여물이 남는다. release 경로에서 비운다. key의 `.tolist()`가 sync를 하나 더하지만 그 시점은 첫 step의 logit을 기다리는 구간이다.
- **검증 방법**: test_stt.py:1766을 확장하여 generate 두 번에 isin이 한 번만 불리고 score가 원본과 bit 동일함을 본다. MSI에서 generate 호출당 시간을 잰다.
- **선행 기록**: R80(step당에서 호출당으로 줄임, 채택). 호출 간 cache는 기록에 없다. (검증: 일부 선행)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. mask()가 processor instance에만 cache하고 processor는 generate마다 새로 만들어지므로 호출당 isin이 다시 돈다는 주장은 코드와 맞다. R80이 step당에서 호출당으로 줄였고 호출 간 cache는 기록에 없으나, meeting의 0.06 s는 R92가 버린 크기와 같아 우선순위는 낮다. 손실 시나리오: module dict가 CUDA tensor(52 KB)를 모델 release 뒤에도 쥐면 small pool block 2 MB가 empty_cache로 풀리지 않으므로 release 경로에서 비워야 한다. inference_mode에서 만든 tensor의 재사용과 device/vocab/token 집합 key(CPU-only 포함)를 test로 확인한다. test_stt.py:1766 계열에 'generate 2회에 isin 1회, score bit 동일'을 추가한다.

#### LGP-10 · 같은 repo의 WhisperProcessor를 load마다 다시 만든다 (회의당 2회, minority redecode 시 3회)
- **등급**: 영향 B · 정확성 E1 · 공수 S · 우선순위 P1 · 분류 model-lifecycle · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:1555-1569; src/audioanalizer/pipeline/stages/stt.py:592-596,839-867,1303,1346-1348`
- **현재 동작**: `Whisper.load`는 호출마다 `WhisperProcessor.from_pretrained(repo, **kw)`(1562)를 실행한다. 영어 회의에서는 같은 repo가 detection과 catch-all로 2회, `_redecode_minority`가 돌면(stt.py:1303) 3회 로드된다. R26은 processor를 load당 0.24 s(cProfile)로 기록했다.
- **제안**: `Stt._release`가 Whisper를 내릴 때 queue에 같은 모델의 route가 남았거나 `cfg.redecode_minority`가 켜져 있으면 processor를 (repo, cache_dir, offline) 키로 `self._processors`에 보관한다. `Whisper.load(..., processor=None)`에 인자를 추가해, 주어지면 from_pretrained를 건너뛴다. `Stt.__call__` 끝에서 비운다.
- **기대 효과**: R26의 0.24 s는 `_fastload` 이전 cProfile 값이다. tokenizer parse가 대부분 Rust 쪽이라 profiler 팽창이 작다고 보면 plain으로 재load당 0.1-0.2 s이다(추정, 미측정). meeting, fleurs_en, ls_other에서 한 번씩이고 minority redecode가 돌면 한 번 더다. (분석가 원추정: 재로드 한 번당 최대 0.24 s다(cProfile 수치이므로 plain 타이머로 재측정 필요).; 근거 유형: 로그에서 유도)
- **무손실 근거**: 같은 파일에서 만든 feature extractor와 tokenizer다. 사용 중 tokenizer 상태가 변하지 않거나, 변해도 새 객체와 같은 출력을 낸다는 점을 테스트로 보여야 한다.
- **잃을 수 있는 것**: 보관 동안(Granite, Qwen 구간) processor 크기만큼 RAM이 유지된다. 그 구간이 RAM 피크라면 피크가 조금 오른다. tokenizer에 숨은 가변 상태가 있으면 E1이 깨진다.
- **검증 방법**: 재사용 processor와 새 processor로 같은 clip의 features, prompt ids, transcribe 결과가 비트 동일한지 테스트한다. Whisper 두 번째 load 타이머를 비교한다.
- **선행 기록**: R26 (processor 0.24 s, OPEN), R117 (검증: 일부 선행)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. load마다 `WhisperProcessor.from_pretrained`가 도는 것(1562), idle Whisper가 596에서 release되는 것, `_redecode_minority`가 1303에서 다시 load하고 1348에서 release하는 것을 코드에서 확인했다. Whisper wrapper가 processor에서 쓰는 것은 `eos_token_id`, `tokenizer.decode/encode`, `get_prompt_ids`, `feature_extractor(...)`뿐이고 `set_prefix_tokens` 같은 변경 호출은 stages 코드에 없다. transformers 내부의 숨은 상태는 .venv를 볼 수 없어 확인하지 못했으므로 E1로 두고 test로 증명한다. processor 세 건(SMW-08, SML-07) 가운데 module 전역 없이 Stt가 수명을 쥐는 이 안을 대표로 한다. 손실 후보는 보관 구간(Granite, Qwen, aligner)의 host RAM 수십 MB(미측정)뿐이다. peak RAM이 그 구간이면 +1 % 미만으로 오른다. guard: `Stt.__call__`의 정상 종료와 예외 종료 모두에서 비운다. key는 (repo, cache_dir, offline)이다. test는 재사용 processor와 새 processor의 features, prompt ids, decode 문자열 동일성과 from_pretrained 호출 횟수를 본다. SMW-07을 채택하면 이 항목은 거기에 흡수된다. 먼저 processor 생성의 plain timer를 잰다.
- **동일 제안(병합됨)**: SML-07, SMW-08

#### LGP-13 · `_trim_cuda_cache`가 batch마다 캐시를 비워 같은 shape의 다음 batch가 다시 할당한다 (비용 미측정)
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 memory-vram · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:191-205,789,830,938,962,1639; src/audioanalizer/pipeline/stages/speaker_stt.py:550-561,572-576`
- **현재 동작**: batched decode가 끝날 때마다 reserved - allocated > 512 MiB면 `empty_cache()`를 부른다. DiCoW는 quick meeting에서 batch 4회(같은 batch 크기, 30 s window)인데 batch마다 블록을 반납했다가 다시 cudaMalloc한다. 호출 수는 Granite ceil(C/12), DiCoW ceil(windows/batch)로 T에 비례한다. trim과 재할당 시간은 registry에 없다.
- **제안**: 먼저 trim 횟수와 'trim + 다음 batch의 재할당' 시간을 잰다. 유의한 크기면 조건에 run 피크를 새로 만들 수 있을 때만이라는 항을 더한다. 예: `memory_reserved() + _CUDA_CACHE_SLACK > max_memory_reserved()`일 때만 비운다. DiCoW 구간(약 2.3-2.6 GB)은 Granite 피크(4.8 GB) 아래라 trim이 생략된다.
- **기대 효과**: 측정값이 없다. 간접 상한: `Stt._release`(gc + empty_cache)가 6회 0.92 s이고 gen2 수집이 회당 약 0.04 s이므로, 모델 전체를 비우는 empty_cache도 0.1 s 안팎이다. 1-2 GB cache의 trim과 재할당은 batch당 수십 ms 이하로 본다. quick meeting(batched 호출 약 7회)은 0.1-0.3 s 이하이고, 100분 회의(DiCoW 약 80 batch)는 2-8 s로 전체의 0.5 % 미만이다. (분석가 원추정: 측정 필요다. trim 한 번이 수십 ms면 100분 회의(DiCoW batch 약 80회)에서 수 초가 될 수 있다.; 근거 유형: 측정 필요)
- **무손실 근거**: 쓰이지 않는 캐시 블록의 반납 시점만 바뀐다(R97: 결과에 영향 없음).
- **잃을 수 있는 것**: 구간 안에서 fragmentation으로 reserved가 자랄 수 있다. 조건식이 run 피크 초과만 막으므로 구간 피크는 오를 수 있다. Windows spill 방지라는 R97의 목적을 유지해야 한다. `max_memory_reserved`는 프로세스 누적값이라 다파일 프로세스에서는 run 시작 때 기준을 다시 잡아야 한다.
- **검증 방법**: trim 호출 수와 시간, 구간별 `max_memory_reserved`를 로그로 비교한다. quick meeting과 30분 이상 회의 한 개로 wall과 피크 CUDA를 A/B한다.
- **선행 기록**: R97 (trim 도입, 시간은 미측정) (검증: 일부 선행)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 가능 · 판정 가드 조건부 유지. 호출 지점 5곳과 512 MiB 조건은 맞다. 'DiCoW가 batch마다 실제로 trim한다'는 것은 확인 불가이다. batch 8의 eager encoder attention 임시 tensor 크기로 보아 그럴 가능성은 높다. 출력에는 영향이 없다(E0). 그러나 제안한 조건식은 메모리에서 손실이 가능하다. `max_memory_reserved`는 프로세스 누적값이라 낡은 고점이 기준이 된다. 다음 batch의 shape이 다르면(마지막 작은 batch, OOM으로 반으로 나눈 batch, 길이가 다른 Granite group) 남은 cache 위에 새 block이 얹혀 batch 안의 reserved 고점이 지금보다 높아진다. 캠페인이 재는 peak CUDA(allocated)에는 보이지 않지만 Windows spill을 좌우하는 것은 reserved이며, 이것이 R97의 도입 이유이다. guard: 다음 batch가 같은 shape임을 호출자가 알 때만(DiCoW의 꽉 찬 batch 연속) trim을 건너뛴다. shape이 바뀌기 전과 stage 끝에서는 지금처럼 비운다. A/B는 구간별 `max_memory_reserved`와 shared memory 사용을 본다. 먼저 trim 횟수와 'trim + 다음 batch의 첫 할당' 시간을 재고, batch당 10 ms 미만이면 버린다.

#### SMW-12 · beam 순서가 그대로인 step에서도 self-attention cache reorder graph를 replay한다
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 gpu-inference · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:1281-1298; src/audioanalizer/pipeline/stages/stt_models.py:1162-1169`
- **현재 동작**: `reorder`는 매 beam step에서 `self.beam.copy_(beam_idx)` 뒤 bucket graph를 replay한다(1288-1292). `beam_idx`가 항등 순열이어도 64개 tensor의 index_select와 copy를 그대로 수행한다. replay는 쓰인 위치 20/60/120/250에서 step당 0.89/1.27/2.44/5.20 ms이다(R81). step 전체 16-17 ms가 GPU에 묶여 있으므로(R88) 이 시간은 wall에 그대로 든다.
- **제안**: 먼저 bench에서 `beam_idx`가 `arange`인 step의 비율을 센다(출력에 영향 없는 counter). 비율이 충분하면 `reorder`가 `beam_idx.tolist()`로 항등 여부를 보고 항등이면 replay 없이 True를 반환한다. host sync가 stop-check보다 약간 앞으로 옮겨질 뿐이고 step당 sync 수는 1회 늘어난다.
- **기대 효과**: meeting의 beam step 약 690개의 reorder replay 합은 약 0.9 s(R81의 0.89-2.44 ms)가 상한이다. 항등 비율 p에서 0.9p s를 벌고 비항등 step마다 추가 sync 0.05-0.15 ms를 낸다: p = 0.3이면 약 +0.2 s, p가 0.1 아래면 손해이다. p는 기록에 없다. (분석가 원추정: 측정 필요: 항등 비율. 비율 p, 평균 replay 1.3 ms, 추가 sync 약 0.1-0.15 ms라면 step당 1.3p - 0.15 ms이다. meeting의 beam step 약 700개에서 p = 0.3이면 약 0.17 s이고 p가 0.12 아래면 손해이다.; 근거 유형: 측정 필요)
- **무손실 근거**: 항등 순열의 reorder는 각 행을 자기 자신에 복사하므로 cache 값이 바뀌지 않는다. 건너뛰어도 cache 상태가 같다.
- **잃을 수 있는 것**: 항등이 드물면 추가 sync만큼 느려진다(규칙 3). 그래서 비율 측정이 먼저이다. R72, R88은 sync 위치를 옮기는 변경이 중립임을 보였으나 여기서는 sync가 하나 늘어난다.
- **검증 방법**: 16 clip bench에서 항등 비율과 변경 전후 beam search 시간을 순서를 바꿔 세 번 잰다. token 동일성(846 token)을 확인한다. tiny Whisper test로 건너뛴 경우의 sequence와 score 동일을 본다.
- **선행 기록**: R76, R81(reorder를 graph replay로), R89(fused reorder: 기각). 항등 생략은 기록에 없다. (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. reorder가 beam_idx 내용과 무관하게 replay하는 것은 코드와 일치하고, 항등 순열의 index_select + copy는 값을 바꾸지 않으므로 출력은 E0이다. 위험은 속도뿐이다: tolist()가 step당 host sync를 하나 더 만들고, 비항등 step에서는 sync 뒤에야 replay를 띄우므로 GPU가 그만큼 쉰다. transformers 5.22.2의 beam loop에서 reorder가 stop-check sync보다 앞인지는 .venv를 읽지 못해 확인 불가다. p는 언어와 발화에 따라 달라 한 항목이라도 순손해면 규칙 (3) 위반이므로, 먼저 출력에 영향 없는 counter로 quick suite 6개 항목 각각의 p를 세고, 16 clip bench에서 순서를 바꿔 3 round 재서 모든 항목에서 0 이상일 때만 채택한다. 건너뛴 step 뒤의 bucket capture(첫 비항등 step에서 일어남)와 sequence, score 동일을 tiny Whisper test로 확인한다.

#### SML-08 · _GraphStep capture의 warm-up 2 step을 버리는 계산 대신 실제 decode의 첫 step들로 쓴다
- **등급**: 영향 B · 정확성 E1 · 공수 M · 우선순위 P2 · 분류 gpu-inference · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:372-382 (warm-up과 capture), 384-422 (load/load_row가 초기화된 layer.keys를 전제), 561-570, 596-621`
- **현재 동작**: `_GraphStep.__init__`은 capture 전에 side stream에서 `step()`을 두 번 eager로 돌리고(376-378) 그 결과를 버린다("the warm-up's writes are overwritten by every load"). eager step은 `_GraphGreedy` docstring 기준 token당 60-70 ms(launch 지배)다. capture는 speech LLM load마다 최소 1회, cache가 자라면 그때마다 다시 일어난다.
- **제안**: buffer와 static cache 할당만 `__init__`에서 하고(cache layer는 warm-up forward 없이 미리 초기화), prompt 상태를 `load` / `load_row`로 넣은 뒤 decode의 2번째와 3번째 token을 같은 side stream에서 eager `step()`으로 실제 계산해 `nxt`, `lp`를 수집한다. 그 다음 capture하고 replay로 이어 간다. 남은 token이 2개 미만인 decode만 지금처럼 버리는 warm-up을 쓴다.
- **기대 효과**: 60-70 ms는 generate 경유 token 시간(docstring)이고 직접 step()의 eager 시간과 _GraphStep.__init__ 시간은 측정된 적이 없다. capture당 2 x (eager 30-60 ms - replay 약 10 ms) = 0.04-0.1 s, run당 capture 2-4회로 0.1-0.3 s로 본다. (분석가 원추정: capture당 eager step 2회 약 0.13 s(60-70 ms x 2, 1행 기준 정적 추정). quick meeting은 Granite와 Qwen3-ASR 각 1회 이상이라 약 0.25 s, cache가 자라는 run은 그만큼 더다. 3행 eager step 시간은 측정 필요.; 근거 유형: 정적 추정)
- **무손실 근거**: eager step과 replay는 같은 buffer에 같은 kernel 열을 같은 인자로 실행한다. 첫 호출의 kernel 선택이 warm 상태와 같은지는 token과 log-prob의 bit 비교 시험으로 증명해야 한다.
- **잃을 수 있는 것**: warm-up이 해 주던 지연 초기화(할당, kernel 선택)가 실제 계산에 섞여 첫 두 token이 replay와 다른 kernel을 탈 수 있다(시험이 잡아야 한다). transformers 5.22.2의 StaticCache에 forward 없이 초기화하는 길이 있는지 확인하지 못했다. R99의 pool과 stream 규칙을 건드리는 변경이다.
- **검증 방법**: tiny Qwen3 float64 CUDA 시험에서 '첫 decode(capture 포함)의 token과 log-prob == 이미 capture된 step으로 한 같은 decode'를 bit로 비교한다. MSI에서 `_GraphStep.__init__` 시간과 capture 횟수를 arm 사이에 비교한다.
- **선행 기록**: R98, R99 (warm-up 2 step은 채택된 설계; 그 계산을 재사용하는 것은 기록에 없다) (검증: 일부 선행)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. warm-up 2 step이 버려지는 것은 맞다(capture 중의 step()은 기록만 된다). 그러나 load/load_row는 warm-up forward가 만들어 둔 StaticCache layer의 keys/values에 쓰므로, forward 없이 layer를 초기화하는 길이 5.22.2에 있는지가 선결 조건이고 여기서는 확인 불가이다(private API 의존, 실패 시 지금의 warm-up으로 fallback 필요). eager 첫 호출의 kernel이 replay와 bit 동일한지는 tiny float64 test로는 부족하고 MSI에서 bf16 실모델 14 chunk의 token/log-prob bit 비교가 필요하다. side stream의 nxt/lp 읽기 동기화와 R99의 해제 순서를 지켜야 한다. 먼저 __init__의 warm-up 구간 시간과 run당 capture 횟수를 잰다. 0.1 s 미만이면 버린다.

#### SMW-03 · DiCoW의 timestamp decode에서 transformers의 timestamp logits processor가 step마다 행별 Python loop와 host sync를 돈다 (추정, 소스 확인 필요)
- **등급**: 영향 B · 정확성 E1 · 공수 M · 우선순위 P2 · 분류 gpu-inference · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:211-256 (patch 방식), 1664-1669, 1865-1870; src/audioanalizer/pipeline/stages/speaker_stt.py:274; src/audioanalizer/config.py:133-136 (beam_size 1, batch_windows 8)`
- **현재 동작**: DiCoW는 `timestamped = True`(speaker_stt.py:274)라서 `return_timestamps=True`로 generate를 부른다(1868). 이때 transformers가 `WhisperTimeStampLogitsProcessor`를 넣는다. 내가 아는 4.x 구현은 step마다 행별로 `.tolist()`, boolean mask index, tensor 값 slice 경계, `if timestamp_logprob > max_text_token_logprob`를 수행한다. 행당 host sync 3-4회, 8행 batch면 step당 약 30회이다. 5.22.2 소스는 여기서 읽을 수 없어 가정이다. `_cache_suppress_masks`(211-256)는 Suppress 계열 두 processor만 고쳤다. DiCoW decoder는 4층이라 step의 GPU 시간이 작아 이 host 작업이 loop를 묶는다고 본다.
- **제안**: `_cache_suppress_masks`와 같은 방식(속성 probe 후 class 전체 patch, 안 맞으면 원본 유지)으로 `__call__`을 sync 없는 형태로 바꾼다. 쌍 규칙은 정수 tensor 연산으로 전 행을 한 번에 계산한다(마지막과 그 앞 토큰 >= timestamp_begin, 마지막 timestamp 값, 열 index mask와 `torch.where`). `log_softmax(scores.float())`와 행별 1차원 `logsumexp`, `max`는 지금과 같은 호출로 유지한다. 8개의 비교 결과를 device에서 stack하여 `torch.where` 한 번으로 적용한다. `.tolist()`와 `bool()`은 없앤다.
- **기대 효과**: DiCoW 4 batch 7.02 s에서 encoder 5.08-5.20 s를 빼면 1.8-1.9 s이고, score/timing pass 64회와 DTW 약 1.0 s를 빼면 generate 몫은 약 0.8 s이다. processor가 그중 1/4-1/2이라고 보면 0.2-0.4 s(quick meeting)이고 상한은 generate 몫 0.8 s이다. 긴 회의에서는 DiCoW 시간에 비례한다. (분석가 원추정: 측정 필요(DiCoW batch에서 processor `__call__`의 step당 시간). meeting의 DiCoW 4 batch 7.02 s 중 encoder 5.1-5.2 s를 뺀 1.8-1.9 s가 generate, score 64회, word timing 32회이다. generate 몫을 0.8-0.9 s로 보면 그중 0.2-0.5 s가 대상이다. 회의 1시간당 DiCoW 294-612 s(R129)에 비례해 늘어난다.; 근거 유형: 측정 필요)
- **무손실 근거**: processor는 score의 일부 위치를 filter 값으로 덮어쓸 뿐이다. 덮어쓸 위치를 정하는 정수 논리는 정확히 같게 옮길 수 있다. 부동소수 reduction은 행별로 같은 kernel과 같은 shape을 유지한다. 반환 score가 `torch.equal`임을 test로 증명한다.
- **잃을 수 있는 것**: transformers 구현 의존이다. 5.22.2가 이미 vectorize했다면 이득이 없다. 규칙을 잘못 옮기면 timestamp 규칙이 바뀌어 DiCoW 출력이 달라진다. 속성 probe와 소스 hash 고정(R88의 방식)으로 다른 version에서는 원본을 쓴다.
- **검증 방법**: MSI에서 5.22.2의 `WhisperTimeStampLogitsProcessor.__call__` 소스를 먼저 확인한다. 무작위 input_ids(모든 규칙 분기, begin index, timestamp 유무)와 무작위 score로 원본과 `torch.equal`을 보는 property test를 둔다. dicow bench 71 window의 token 동일성과 generate timer를 본다.
- **선행 기록**: R80(suppress mask: 같은 유형의 문제, 채택), R92. timestamp processor는 기록에 없다. (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 저장소 쪽 사실은 확인했다: DiCoW는 timestamped=True, greedy(beam 1), 8 window batch라 step당 8행이다. transformers 5.22.2의 WhisperTimeStampLogitsProcessor 소스는 여기서 확인 불가이며(.venv 금지, laptop에 torch 없음), 4.x 구현(행별 tolist, boolean index, tensor slice 경계, Python 비교)이 그대로라는 것은 가정이다. 이미 vectorize되어 있으면 이득은 0이다. 안전 조건: log_softmax는 원본과 같은 전체 [rows, V] 호출, 행별 1차원 logsumexp/max는 그대로 두고 정수 규칙만 tensor화, 소스 sha256 고정 + 속성 probe로 다른 version은 원본 유지, 무작위 input_ids(모든 분기, begin_index, max_initial_timestamp)에 대한 torch.equal property test, CPU에서 느려지지 않는지 확인. 먼저 MSI에서 소스를 읽고 DiCoW batch의 processor __call__ 시간을 잰다.

#### SML-06 · 두 번째 Whisper load를 from_pretrained 없이, 남겨 둔 module 골격에 _fastload._read로 가중치만 다시 채운다
- **등급**: 영향 B · 정확성 E1 · 공수 L · 우선순위 P2 · 분류 model-lifecycle · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:1555-1569; src/audioanalizer/pipeline/stages/stt_models.py:135-148; src/audioanalizer/pipeline/stages/stt_models.py:1487-1506; src/audioanalizer/_fastload.py:76-126; src/audioanalizer/_fastload.py:283-326; src/audioanalizer/pipeline/stages/stt.py:839-867`
- **현재 동작**: 첫 route가 Whisper가 아닌 파일은 Whisper large-v3를 두 번 load한다(검출 1.36-1.99 s, catch-all route 1.06-1.22 s [R117]). 두 번째도 `Whisper.load`가 processor와 `from_pretrained` 전체를 다시 돈다: WeightTransform 준비 0.90 s(cProfile), processor 0.24 s, meta build 0.20 s [R26]. 같은 2.87 GiB를 `readinto`로만 읽으면 0.69 s다(opt-fl4b [R24]).
- **제안**: 첫 load의 `engaged` 블록에서 `_read`가 돌려준 tensor마다 (path, offset, nbytes, dtype, shape)를 기록한다. load 뒤 모델의 parameter와 buffer를 `data_ptr()`로 그 기록에 대응시킨다(전부 대응될 때만 켠다; 아니면 오늘 경로). 해제 때는 wrapper와 module 골격, processor를 남기고 대응된 parameter의 storage만 비운다(`_wgraph`, `_last_encoding`은 버린다). 다시 필요할 때는 기록된 위치를 4 thread로 `_read`해 같은 parameter에 넣고 `finish()`로 기다린다.
- **기대 효과**: 두 번째 Whisper load 1.06-1.22 s에서 읽기 바닥 0.69 s(opt-fl4b)를 빼면 상한 0.37-0.53 s이고 대입과 대기를 빼면 0.3-0.45 s이다. 첫 route가 Whisper가 아닌 항목(meeting, ls_other, fleurs_en_us)에만 해당하고 minority redecode가 있으면 한 번 더 번다. 0.90/0.24/0.20 s 분해는 cProfile 값이라 그대로 더하면 안 된다. (분석가 원추정: 두 번째 Whisper load 1.06-1.22 s -> 읽기 바닥 약 0.7 s + 대입: 파일당 약 0.3-0.5 s(quick meeting, ls_other, fleurs_en_us처럼 첫 route가 speech LLM인 항목).; 근거 유형: 로그에서 유도)
- **무손실 근거**: 같은 파일 위치의 같은 바이트를 같은 dtype과 shape의 같은 parameter에 넣고, config, generation config, processor는 첫 load의 객체 그대로다. R15와 같은 sha256 전수 비교(새 load 대 재충전)로 증명한다.
- **잃을 수 있는 것**: transformers가 `_read`의 tensor를 복사 없이 parameter로 쓰는지에 달려 있다(fp16 파일 -> fp16 모델인 Whisper만 해당; DiCoW처럼 cast가 끼면 대응이 안 된다). 버전이 바뀌면 대응이 깨질 수 있어 전수 대응 확인과 fallback이 필수다. 골격과 processor가 host RAM에 수십 MB 남고, 파일에 없는 buffer가 GPU에 남으면 그만큼 CUDA를 쥔다.
- **검증 방법**: test_fastload.py에 '재충전한 모델 == 새로 load한 모델'(모든 parameter와 buffer의 sha256, dtype, device, tied weight, config) 시험을 CUDA에서 넣는다. quick suite A/B에서 Whisper 두 번째 load timer, 출력 동일, 재충전 전후 `memory_allocated`를 본다.
- **선행 기록**: R117(1) OPEN, R23 (state_dict 전달과 load_file은 기각됨; 여기서는 transformers에 state_dict를 넘기지 않고 이미 만든 module과 자체 reader를 쓴다), R26 (검증: 일부 선행)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 사실 관계는 R117, R26, R24와 일치하고, R23의 기각 사유(state_dict 전달, load_file)는 이 방식에 적용되지 않는다. R68과 R69가 일부만 덮는 open lead이다. SMW-07과 같은 변경이므로 하나로 합쳐야 하고, processor 재사용(LGP-10, SMW-08, SML-07)은 이것의 부분집합이다. 손실 시나리오: (1) 남겨 둔 골격과 processor가 Granite/Qwen 구간 동안 host RAM에 남아 peak RAM이 오른다(크기 미측정). (2) 파일에 대응되지 않는 buffer가 GPU에 남으면 다음 모델의 CUDA 여유가 준다. (3) 새 wrapper라면 초기화되는 상태(_wgraph_off, _wgraph, _last_encoding, _ahead)를 되돌리지 않으면 graph가 꺼진 채 이어질 수 있다. (4) tied weight(proj_out과 embed_tokens)는 data_ptr가 겹친다. transformers가 _read의 tensor를 복사 없이 parameter로 쓰는지는 확인 불가이므로 전수 대응 실패 시 현행 경로로 가는 fallback이 필수다. guard: park 직후 memory_allocated가 현행 release 뒤와 같은지, 재충전 모델이 새 load와 sha256, dtype, device, tied weight, config, generation config까지 같은지 CUDA test로 보고, 재충전 실패(OOM, 파일 오류)는 새 load로 넘긴다. 먼저 run 안에서 4 thread _read만의 시간을 재서 0.3 s 이상 남는지 확인한다.

#### SMW-07 · 두 번째 Whisper load가 processor와 모델 골격을 처음부터 다시 만든다: 골격을 남기고 weight만 다시 읽는 park/unpark
- **등급**: 영향 B · 정확성 E1 · 공수 L · 우선순위 P2 · 분류 model-lifecycle · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:1555-1569; src/audioanalizer/pipeline/stages/stt_models.py:135-148; src/audioanalizer/pipeline/stages/stt.py:592-596,854-867,985-989; src/audioanalizer/_fastload.py:283-326`
- **현재 동작**: 첫 route가 Whisper가 아닌 파일은 large-v3를 두 번 load한다(검출 1.99 s, route 1.22 s: 과제 수치. R117(1): 1.06-1.36 s씩). `Whisper.load`는 매번 `WhisperProcessor.from_pretrained`(0.24 s)와 `from_pretrained`(WeightTransform 0.90 s, meta-device 구성 0.20 s: R26, cProfile 기준)를 다시 한다. weight 읽기 자체의 바닥은 `_fastload`의 0.69 s이다(R24).
- **제안**: `Whisper.park()`: wrapper를 버리는 대신 각 parameter의 storage만 비우고(`p.data`를 빈 tensor로 교체; 첫 load 때 parameter별 safetensors key, shape, dtype을 기록), graph step과 kept encoding을 버린다. `Whisper.unpark()`: 같은 safetensors tensor를 `_fastload`의 reader로 device에 바로 읽어 `p.data`에 넣고 tied weight(proj_out과 embed_tokens)는 같은 tensor로 다시 묶는다. module, config, generation config, processor는 host에 남는다. `Stt._idle`이 release 대신 park를 부르고, 실패하면 일반 load로 간다.
- **기대 효과**: 두 번째 Whisper load의 plain wall은 1.06-1.22 s이고 같은 2.87 GiB를 4 thread readinto로 읽는 바닥이 0.69 s(R24)이므로 상한은 0.37-0.53 s이다. header parse, tensor 1,259개 생성, wrapper 재구성을 빼면 load당 0.3-0.45 s로 본다(meeting, fleurs_en, ls_other; minority redecode가 돌면 한 번 더). LGP-10의 processor 몫은 여기에 포함되어 더해지지 않는다. (분석가 원추정: 두 번째 load 1.22 s가 읽기 바닥 0.7-0.8 s 근처로 내려가 파일당 0.4-0.5 s이다(fleurs_en, ls_other, meeting처럼 Whisper를 두 번 load하는 항목). 측정 필요: R26의 구성 요소는 cProfile 값이라 실제 wall 몫은 더 작을 수 있다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 같은 파일의 같은 byte가 같은 module의 같은 parameter에 들어간다. unpark 뒤의 state_dict가 새 load의 state_dict와 tensor별 `torch.equal`임을 test로 증명한다.
- **잃을 수 있는 것**: park 동안 CUDA가 완전히 비지 않으면 6 GB 카드에서 치명적이다(`memory_allocated`가 baseline으로 돌아가는지 확인 필수). key 대응이나 tied weight 처리가 틀리면 잘못된 weight로 decode한다. host RAM에 골격과 processor가 다른 모델 구간 동안 남는다(수십 MB 추정, 측정 필요). transformers 내부 구조에 의존한다.
- **검증 방법**: MSI에서 unpark 뒤 state_dict 동일성과 park 뒤 `torch.cuda.memory_allocated`를 확인한다. router test(test_stt_router.py:213 계열)에 park된 Whisper가 다음 모델 load 전에 CUDA를 비우는지 추가한다. quick suite A/B로 출력 동일, peak RAM/CUDA, load timer를 본다.
- **선행 기록**: R117(1)(OPEN), R68, R69, R115. R23(from_pretrained에 state_dict 전달: 거부됨)은 from_pretrained를 부르지 않으므로 해당하지 않는다. R26(load 구성 요소). (검증: 기각 이력 있으나 새 각도)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 코드 사실은 맞다. R23(state_dict 전달 거부, generation config 누락)의 사유는 골격에 config와 generation config가 남으므로 해당하지 않는다. SML-06과 같은 변경이므로 하나로 합쳐야 한다. 제안에 빠진 점: 0.69 s 바닥은 reader thread 4개 기준이고 `_fastload._read`는 `_Load` 객체와 thread별 pinned buffer를 요구하므로 unpark 전용 4-thread reader가 필요하다. 손실 시나리오: (1) park 뒤 parameter storage를 graph step, static cache, `_last_encoding`, `_ahead` 중 하나라도 잡고 있으면 R90처럼 다음 모델 load 때 CUDA가 +3 GB가 된다. (2) file key와 parameter 대응, tied `proj_out`이 틀리면 잘못된 weight로 decode한다. (3) `_wgraph_off` 같은 wrapper 상태가 넘어가면 지금(새 wrapper)과 경로가 달라진다. (4) 골격과 processor가 Granite / Qwen 구간에 host RAM에 남는다(수십 MB 추정, 미측정). guard: park 직후 `memory_allocated`가 baseline이 아니면 일반 release로 되돌린다. unpark 뒤 state_dict 전체를 새 load와 `torch.equal`로 비교하는 MSI test를 둔다. wrapper는 새로 만든다. 실패하면 골격을 버리고 일반 load로 간다. CPU-only와 `_fastload` off에서는 쓰지 않는다. 먼저 두 번째 load의 plain timer를 read / processor / 나머지로 나눠 재서 0.3 s가 실제로 있는지 확인한다.

### 6.8.4 채택 후보 (영향 C: 미세 최적화 · 코드 건강)

#### SML-10 · _find_item의 단어별 정규식 compile을 token key 캐시로 없앤다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 caching · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:2431-2435; 호출 2409-2417; 유일한 호출처 src/audioanalizer/pipeline/stages/stt.py:1185`
- **내용**: `words_from_alignment`가 item마다 `_find_item`을 부르고, 거기서 `re.compile(r"[^\w\s]*".join(map(re.escape, token)))`를 매번 만든다(2434). Python `re`의 내부 캐시는 512개라, 서로 다른 단어가 그보다 많은 긴 회의에서는 같은 단어도 다시 compile된다. hit일 때도 escape와 join, 캐시 조회 비용은 남는다. → `@functools.lru_cache(maxsize=8192)`를 붙인 `_item_pattern(token)`이 compile된 pattern을 돌려주게 하고 `_find_item`은 `_item_pattern(token).search(text, cursor)`만 한다. pattern 문자열은 지금과 같다.
- **효과와 무손실 근거**: 첫 등장 단어의 compile은 캐시로도 남는다. quick meeting은 수 ms이고, 100분 회의는 서로 다른 token 약 2,000-2,500개에 512개 FIFO 재miss 1,500-2,500회 x 약 0.1 ms로 0.15-0.25 s이다(pattern당 compile 시간은 미측정). (정적 추정) / 같은 pattern 문자열로 compile한 같은 정규식 객체를 재사용한다: `search` 결과가 같다.
- **검증 판정**: 사실 확인 · 이득 과대 · 손실 구성상 없음 · 판정 유지. _find_item이 단어마다 re.compile을 부르는 것은 맞고, 호출처는 speech LLM + aligner 경로(stt.py:1185)뿐이라 Whisper 경로 파일에는 이득이 없다. 같은 pattern 문자열의 같은 정규식이므로 결과는 구조상 동일하다. 손실은 lru_cache가 쥐는 pattern 메모리뿐이며 maxsize를 2048-4096으로 낮추면 수 MB 이하이다. SMW-20이 같은 변경이고 이 항목이 더 완전하다. 무작위 text/token 동등성 test를 붙이면 충분하고, 100분 합성 transcript의 cProfile로 크기만 확인한다.

#### SML-09 · 모델 해제의 무조건 gc.collect()를 CUDA 할당량 확인 뒤 필요할 때만 부른다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 model-lifecycle · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/stt.py:859-867; src/audioanalizer/pipeline/stages/stt.py:1197-1202; src/audioanalizer/pipeline/runner.py:62-85`
- **내용**: `Stt._release`는 `del self._models[k]` 뒤 매번 `gc.collect()`와 `empty_cache()`를 부른다(866-867). aligner unload도 같다(1201-1202). quick meeting에서 6회에 0.92 s다 [R42]. 이 파일의 wrapper는 순환 참조를 만들지 않게 짜여 있다(`_WhisperStep`은 weakref, `_GraphStep`의 `step` closure는 `__init__` 밖으로 나가지 않는다). 모델이 refcount만으로 풀린다면 전체 수집은 순수 비용이다. → `_load`에서 load 직전의 `torch.cuda.memory_allocated()`를 key별로 기록한다. `_release`에서 `del` 뒤 그 값이 기록값 이하로 돌아왔으면 `gc.collect()`를 건너뛰고, 아니면 지금처럼 수집한다. `empty_cache()`는 그대로 둔다(R97의 단편화 사유).
- **효과와 무손실 근거**: runner.py:62-66의 opt-gc-n18c 기록상 gc.freeze 뒤 STT 시작 이후의 모든 collection이 합쳐 0.29 s이므로 release 6회의 gc 몫은 그보다 작다(추정 0.1-0.18 s). 0.92 s의 대부분은 남겨 두는 empty_cache이고, 건너뛴 쓰레기는 자동 gen2 collection이 나중에 치우므로 순이득은 0.05-0.15 s 수준이다. (측정 필요) / 수집 여부는 출력에 관여하지 않는다. CUDA 메모리는 할당량이 load 전 수준으로 돌아온 것을 확인한 경우에만 수집을 생략하므로 다음 load가 보는 여유가 같다.
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 가능 · 판정 가드 조건부 유지. 'gc가 절반이면 0.4 s'는 과대다: freeze 이후 전체 collection 비용 0.29 s가 상한이다. 'wrapper가 순환 참조를 만들지 않는다'는 transformers 모델 내부와 예외 traceback까지는 증명되지 않았다(R114의 traceback이 모델을 잡은 선례, stt.py:2230의 주석). memory_allocated 기준은 다른 thread가 그 사이 CUDA 메모리를 풀거나 잡으면 틀릴 수 있고, 틀린 방향이 '수백 MB의 쓰레기가 남은 채 다음 모델 load'이면 headroom 90-171 MB인 항목에서 shared memory로 넘친다(규칙 4의 최악). host 쪽 순환 쓰레기가 늦게 치워져 peak RAM도 달라질 수 있다. guard: 먼저 _release 안에서 gc.collect와 empty_cache를 따로 재고 gc 몫이 0.1 s 미만이면 버린다. 채택한다면 모델 수명 중 예외가 없었고, 모델의 weakref가 죽었고, 할당량이 load 전 값 이하일 때만 생략하며, quick suite의 peak CUDA와 peak RAM이 MB 단위로 같은지 확인한다.

#### SMW-11 · router의 Whisper route는 다음 chunk의 feature를 미리 만들지 않는다 (검출과 DiCoW만 ahead)
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 concurrency · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:1703-1754; src/audioanalizer/pipeline/stages/stt.py:607-618,710-719,993-1000,2304-2316`
- **내용**: `_features_ahead`는 `detect_language(ahead=)`(1590-1591)와 DiCoW의 `_decode_windows`(speaker_stt.py:553-555)에서만 불린다. Whisper route의 chunk는 `_whisper_chunk`에서 `model.transcribe`로 가서 `_features`가 그 자리에서 feature를 만든다(GPU는 그동안 쉰다). feature는 clip당 7.3 ms(R70 중앙값)에서 21 ms(40회 0.83 s)이다. fleurs_ja는 61회 중 44회를 실제로 encode한다(R94). 이 부분은 stt.py의 route loop(574 이하)를 다 읽지 못한 채 호출 지점만 확인한 것이다. → Whisper route의 loop가 현재 chunk를 decode하기 전에, 다음 chunk의 encoding이 `state.encodings`에 없을 때만 `model._features_ahead([다음 clip], sr, thread=True, keep=True)`를 부른다. route가 끝나면 `forget_encoding()`으로 남은 것을 버린다. DiCoW와 같은 worker thread와 같은 대조(`_take_ahead`)를 쓴다.
- **효과와 무손실 근거**: R94의 '44 of 61'은 검출 encode를 포함한 수로 보인다(확인 불가). 검출 8.2 s / 0.25 s = 약 33회를 빼면 route의 실제 encode는 약 11회이다. 따라서 fleurs_ja 상한은 11 x 7-21 ms = 0.08-0.23 s이고, beam loop와의 GIL 경합을 감안하면 0-0.15 s이다. meeting은 Whisper chunk 5개 대부분이 검출 encoding을 seed로 받으므로 0.05 s 이하이다. (로그에서 유도) / 같은 sample에서 같은 함수로 만든 feature를 먼저 만들 뿐이다. worker thread에서 만든 feature가 47/47 동일함이 이미 확인되어 있다(R70, test_stt.py:1119).
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 가능 · 판정 가드 조건부 유지. `_features_ahead` 호출이 검출과 DiCoW뿐이라는 것은 맞다. 그러나 route에서 새로 encode하는 clip의 대부분은 '다음 chunk'가 아니라 sparse redecode의 part(`_whisper_parts`)와 split part이므로, 제안대로 route loop에만 넣으면 대상이 거의 없다. R70은 main thread가 GPU만 기다리는 검출에서도 이득을 잡음과 구분하지 못했다. beam loop는 step마다 Python을 돌리므로 worker의 feature 계산이 GIL을 나눠 써서 오히려 느려질 수 있다(속도 손실 가능). R128(DiCoW 8.67 -> 8.36 s)이 유일한 긍정 근거이다. guard: `keep=True`와 route 끝의 `forget_encoding`, bound method나 clip 참조를 route 밖에 남기지 않는 router test(R90의 누수 재발 방지), part loop까지 포함한다. 측정은 fleurs_ja에서 순서를 바꿔 3회 하고, 이득이 잡음 안이면 넣지 않는다.

#### SML-12 · _GraphStep.load의 prefill cache gather 복사와 load_row의 행마다 반복되는 cumulative_length.fill_을 없앤다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 gpu-inference · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:384-401; src/audioanalizer/pipeline/stages/stt_models.py:408-422`
- **내용**: `load`는 `theirs.keys[idx]`와 `theirs.values[idx]`(391-392)로 layer마다 advanced-index 복사본을 만든 뒤 `copy_`한다. 단독 decode(b == rows == 1, Qwen3-ASR의 모든 decode와 Granite의 단독 decode)에서 idx는 [0]이라 이 gather는 순수 중복이다: Granite 80회, Qwen3-ASR 56회의 kernel launch가 decode마다 더 든다. `load_row`는 행마다 모든 layer의 `cumulative_length.fill_(n)`(417)을 같은 값으로 다시 쓴다. → `load`: `b == self.rows`면 `mine.keys[:, :, :n].copy_(theirs.keys)`로 직접 복사한다. 여분 행이 있으면 앞 b행은 직접 복사하고 나머지는 `fill_spare`처럼 마지막 행을 `expand`해 채운다. `mask`와 `first`도 같은 식으로 한다. `cumulative_length.fill_(n)`은 `begin_rows`에서 layer당 한 번만 한다.
- **효과와 무손실 근거**: 단독 decode당 gather 56-80회 x 약 30 us = 약 2-3 ms. fleurs_ko_kr 16 decode에서 약 40 ms, quick meeting에서 수십 ms다(정적 추정). (정적 추정) / 같은 값을 같은 cache 위치에 쓴다: 중간 복사본만 없어진다.

#### SML-15 · 호출마다 다시 만드는 상수들: qwen_language_code의 dict, _language_probs의 index tensor, Granite chat template 렌더
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:966-970; src/audioanalizer/pipeline/stages/stt_models.py:1803-1812; src/audioanalizer/pipeline/stages/stt_models.py:719-725`
- **내용**: `qwen_language_code`는 호출마다 `{v: k for k, v in _CODE_ALIASES.items()}`를 만든다(970). `Whisper._language_probs`는 detect 호출마다(quick meeting 35회) `torch.tensor([[self._sot]], device=...)`와 100개 언어 id의 `idx` tensor를 host에서 새로 올린다(1807-1810). `GraniteSpeech._inputs`는 clip마다 같은 (language, keywords)로 `apply_chat_template`을 다시 렌더한다(722-723). → alias 역사전을 module 상수로 둔다. `_language_probs`의 `ids`, `codes`, `idx`를 instance에 device별로 한 번 만들어 둔다. Granite의 prompt 문자열을 `(language, tuple(keywords))` key로 instance에 캐시한다.
- **효과와 무손실 근거**: quick meeting에서 합계 수 ms(35 x 작은 H2D 복사 2회 약 3 ms + 렌더 약 20회 x 0.1-1 ms). keywords가 수백-2,000개면 렌더 절약이 clip당 수 ms로 커진다. (정적 추정) / 같은 입력에서 같은 값이 나오는 순수 계산의 결과를 재사용한다. tensor는 같은 값, dtype, device다.

#### SML-16 · _greedy_decoder의 생성 실패가 generate fallback으로 가지 않고 chunk 실패로 번진다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 correctness-bug · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:660-676; src/audioanalizer/pipeline/stages/stt_models.py:654-658; src/audioanalizer/pipeline/stages/stt_models.py:735; src/audioanalizer/pipeline/stages/stt_models.py:776; src/audioanalizer/pipeline/stages/stt_models.py:889; src/audioanalizer/pipeline/stages/stt_models.py:929`
- **내용**: `_greedy_decoder()`는 `transcribe`, `transcribe_many`, `batch_ahead`에서 try 밖에서 불린다. `usable`은 예외를 삼키지만 그 뒤의 `int(getattr(self.model.config, self._graph_remap))`(672)과 `_GraphGreedy(..., pad_id=pad if pad is not None else eos[0])`(673-675, `int(None)` 가능)는 보호되지 않는다. docstring(638-642)은 실패하면 generate로 간다고 약속하지만, 이 경로의 예외는 호출자로 그대로 올라간다. → `_greedy_decoder`의 생성부(667-675)를 try로 감싸 예외 시 `self._greedy_failed(exc)`를 부르고 None을 돌려준다. 이후 호출은 `_greedy_off`로 generate 경로를 탄다.
- **효과와 무손실 근거**: 속도 이득은 없다. config에 `audio_token_id`가 없거나 eos와 pad가 모두 없는 checkpoint(fine-tune 산출물 등)에서 chunk 실패 대신 정상 decode가 된다. (정적 추정) / 정상 checkpoint에서는 예외가 없어 경로가 같다. 달라지는 것은 지금 예외로 끝나는 경우뿐이다.

#### SMW-14 · 실패한 attempt의 alignment weight가 ladder가 끝날 때까지 host에 남는다 (attempt당 최대 27 MB)
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 memory-ram · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:1655-1656; src/audioanalizer/pipeline/stages/stt_models.py:1964-1966; src/audioanalizer/pipeline/stages/stt_models.py:2037-2047`
- **내용**: eager(기본)에서는 `timing`이 True라서(1655-1656) 모든 attempt의 `_score`가 head weight를 float32로 host에 내린다(1966: 10 x (n+5) x F x 4 byte). `decode_with_fallback`은 실패한 결과를 `tried`에 모두 둔다(2045). 448 token까지 달린 attempt는 약 27 MB이고 여섯 번 실패하면 약 160 MB가 함께 남는다. 선택되는 것은 하나뿐이다(2046-2047). → `decode_with_fallback`이 실패한 attempt를 `tried`에 넣을 때, 더는 선택될 수 없는 결과의 weight를 `replace(r, weights=None)`으로 버린다. 선택 규칙(no-loop pool 우선, avg_logprob 최대, 동률은 앞선 것)을 그대로 따라 class별 현재 최선만 weight를 유지한다(최대 2개, no-loop 결과가 생기면 1개). 반환되는 `WhisperScore`는 지금과 같은 객체이다.
- **효과와 무손실 근거**: 전부 실패하는 ladder에서 host RAM이 최대 4-5 x 27 MB = 110-135 MB 줄어든다(448 token 기준). 보통 길이에서는 수 MB이다. 이 순간이 peak RAM인지는 측정 필요하다. 시간 이득은 없다. (정적 추정) / 최종 선택(2046-2047)은 avg_logprob과 no-loop 여부만 본다. weight를 버리는 대상은 그 규칙으로 선택될 수 없는 결과뿐이므로 반환값이 같다.

#### SMW-15 · ladder에서 앞선 attempt와 같은 token이 나오면 `_score`를 다시 돈다
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 caching · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:1664-1673`
- **내용**: `attempt`는 temperature마다 generate 뒤 `_score`를 부른다(1670-1671). seed가 같은 sampling은 낮은 temperature에서 앞선 attempt와 같은 token 열을 낼 수 있다. `_score`는 (encoding, prompt, init, tokens)의 결정적 함수인데 같은 입력에 teacher-forced pass를 다시 한다(Whisper에서 pass당 수십 ms). → `_finish` 안에 `tuple(tokens)`(timestamped면 `tuple(seq)`) key의 dict를 두고, 같은 token 열이면 앞선 `WhisperScore`를 그대로 돌려준다. `_finish` 범위의 지역 dict라 수명 문제는 없다.
- **효과와 무손실 근거**: 중복 attempt당 pass 한 번(large-v3에서 약 60 ms: fleurs_ja 37회 2.20 s)이다. 중복 빈도는 측정 필요하다. fallback이 있는 clip에서만 생긴다. (측정 필요) / 같은 encoding과 같은 token 열에 대한 같은 kernel의 결과를 다시 쓴다. key가 값이 의존하는 것(`_finish` 안에서 변하는 것은 token뿐)을 모두 담는다.

#### SMW-16 · `align_words`가 버릴 행(앞 3개, 마지막 1개)까지 median filter에 넣는다
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:2226-2230; src/audioanalizer/pipeline/stages/stt_models.py:2077-2096`
- **내용**: `median_filter(w, medfilt_width, device).mean(axis=0)[n_init - 1 : -1]`(2230)은 [H, R, F] 전체를 filter한 뒤 앞의 `n_init - 1`개 행과 마지막 행을 버린다. filter는 마지막 축을 따라 행마다 독립이다(scipy는 size (1,1,width), torch 경로는 행을 편 뒤 처리: 2088-2095). R = n + 5이므로 20 token clip에서는 16 %의 행이 버려진다. median filter는 호출당 3.4 ms이다(R84). → 표준화(2228-2229, 행 축 통계라 전체 행이 필요)까지는 그대로 두고, filter 직전에 `w[:, n_init - 1 : -1]`로 자른 뒤 filter와 `mean(axis=0)`을 한다. device로 올리고 내리는 byte도 같은 비율로 준다.
- **효과와 무손실 근거**: 호출당 3.4 ms x 4/R이다. R = 25-70에서 0.2-0.5 ms, meeting의 약 45회로 0.01-0.02 s이다. (로그에서 유도) / median은 각 행의 window에서 값을 하나 고르므로 다른 행의 존재와 무관하다. head 축 평균은 원소마다 같은 10개 값을 같은 순서로 더한다. 결과 matrix가 `np.array_equal`임을 test로 본다.

#### SMW-17 · `dtw`가 skewed 비용 배열을 `np.meshgrid`와 fancy index로 채운다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 vectorization · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:2109-2116`
- **내용**: `rows_, cols_ = np.meshgrid(...)`와 `skewed[rows_ + cols_, rows_] = x`(2114-2116)가 n x m 정수 배열 둘과 그 합을 만들고 원소별 scatter를 한다. n = 66, m = 1500에서 약 10만 원소, 448 token에서는 67만 원소와 정수 임시 배열 약 16 MB이다. DTW는 호출당 6.3 ms이다(R84). → `skewed[i + j, i] = x[i - 1, j - 1]`은 flat offset `2(n+1)+1`에서 시작해 strides ((n+2)·8, (n+1)·8)인 (n, m) view와 같다. `np.lib.stride_tricks.as_strided(skewed, shape=(n, m), strides=...)`로 만든 view(시작점은 `skewed.ravel()[2*(n+1)+1:]`)에 `view[...] = x`를 한 번 대입한다. 또는 열 i마다 `skewed[i+1:i+m+1, i] = x[i-1]`의 n회 slice 대입을 한다.
- **효과와 무손실 근거**: 측정 필요. scatter와 meshgrid가 DTW 6.3 ms 중 1 ms 안팎이라고 보면 meeting의 약 45회에서 0.03-0.05 s이다. 448 token의 임시 배열 약 16 MB가 없어진다. (정적 추정) / 같은 값을 같은 위치에 넣는 대입이다. 연산이 없으므로 `skewed`가 원소 단위로 같다.

#### SMW-18 · `_score`가 device→host를 최대 4번 따로 하고, timestamped attempt에서는 버릴 token_probs를 계산한다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 gpu-inference · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:1954-1970; src/audioanalizer/pipeline/stages/stt_models.py:1665-1669`
- **내용**: `float(logp.mean())`, `float(no_speech)`, `token_probs.cpu()`, `weights ... .cpu()`가 각각 sync이다(1966-1969). host→device도 `ids`(1951)와 `targets`(1955) 두 번이다. DiCoW의 score pass는 `replace(score, ..., token_probs=np.zeros(0))`(1668-1669)로 token_probs를 버리는데, text vocabulary softmax와 gather, 전송(1960-1962, 1969)은 이미 수행된 뒤이다. → `torch.cat([logp.mean()[None], no_speech[None], token_probs])`를 한 번 `.cpu()`로 내리고 host에서 나눈다. `_score`에 `probs: bool` 인자를 두어 timestamped의 score pass는 token_probs 계산을 건너뛴다. `targets`는 `ids` tensor의 slice(`ids_t[0, first:]`)로 얻어 host→device 한 번을 없앤다.
- **효과와 무손실 근거**: 호출당 sync 2-3회와 작은 kernel 몇 개로 0.2-0.4 ms이다. meeting 83회로 0.02-0.03 s이다. 측정 필요. (정적 추정) / GPU에서 계산되는 값과 그 연산은 같고 전송 묶음만 바뀐다. 건너뛰는 token_probs는 지금도 버려지는 값이다.

#### SMW-20 · (lens 밖) `_find_item`이 aligner 단어마다 정규식을 새로 compile한다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 caching · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:2431-2435; src/audioanalizer/pipeline/stages/stt_models.py:2411-2417`
- **내용**: `words_from_alignment`가 item마다 `_find_item`을 부르고, 그 안에서 `re.compile(r"[^\w\s]*".join(map(re.escape, token)))`을 한다(2434). `re`의 내부 cache는 512개이고 transformers의 load가 weight별 pattern으로 이를 밀어낸다(R20). 긴 회의에서는 단어 수 W에 비례해 compile이 반복된다. → token을 key로 하는 `functools.lru_cache(maxsize=4096)` 함수가 compile된 pattern을 돌려주게 한다. 탐색(`search(text, cursor)`)은 그대로 둔다.
- **효과와 무손실 근거**: compile 한 번을 50-100 µs로 보면 cache miss가 줄어든 만큼이다. meeting(aligner 단어 약 700개)에서 0.05 s 이하, 100분 회의에서 최대 1 s 안팎이다. 측정 필요. (정적 추정) / 같은 pattern 문자열에서 compile한 같은 정규식을 재사용한다. 탐색 호출과 인자는 그대로이다.

#### SML-13 · replay 루프의 step당 clone 2회와 live 확인을 graph 안 buffer 쓰기로 옮긴다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 gpu-inference · 분석가 신뢰도 low · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:565-570; src/audioanalizer/pipeline/stages/stt_models.py:616-621; src/audioanalizer/pipeline/stages/stt_models.py:354-370`
- **내용**: token마다 host가 `step.live[:b].any()`(slice + any + sync), `step.nxt[:b].clone()`, `step.lp[:b].clone()`을 낸다: step당 작은 kernel 약 4개와 tensor 객체 2개다. quick meeting의 Granite와 Qwen3-ASR 합계 약 1,500-2,000 step이다. → `_GraphStep`에 `[rows, cap]` 크기의 `out_tok`, `out_lp`와 step 계수 tensor를 두고, captured `step()` 안에서 `index_copy_`로 기록하고 `live.any()`도 1원소 buffer에 쓴다. host는 step마다 그 1원소만 읽고, 끝에서 `out_tok[:, :k]`와 `out_lp[:, :k]`를 한 번에 읽는다.
- **효과와 무손실 근거**: step당 작은 kernel 3-4개의 GPU 시간(각 약 10 us)과 launch: 2,000 step에서 약 0.05-0.1 s 이하. R106에 따르면 루프가 GPU-bound라 그 이상은 기대할 수 없다. (정적 추정) / 기록되는 값은 지금 clone하는 `nxt`, `lp`와 같은 tensor의 같은 값이다. 종료 판정도 같은 `live`에서 나온다.

#### SML-14 · Granite transcribe_many가 12 clip의 device 입력을 decode 끝까지 쥐지 않게 group 단위로 만든다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 memory-vram · 분석가 신뢰도 low · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:779-786; src/audioanalizer/pipeline/stages/stt_models.py:583-589; src/audioanalizer/pipeline/stages/stt_models.py:719-725`
- **내용**: greedy 경로는 모든 clip의 `self._inputs(...)`(device 위의 `input_features` 포함, 725의 `.to(self.device)`)를 `prompts` list에 모은 뒤 `decode_rows`를 부르고 끝난 뒤에야 `del prompts`한다(786). 그래서 peak CUDA 순간(3행 step + 한 prompt의 prefill)에 최대 12 clip의 feature가 함께 살아 있다. → `decode_rows`가 prompt list 대신 '필요할 때 하나씩 만드는' iterator를 받게 한다. `next_group`은 후보 group + 1개의 길이만 보므로 그만큼만 미리 만들고, group의 prefill이 끝난 prompt는 바로 버린다. clip별 feature 추출의 연산과 순서는 그대로다.
- **효과와 무손실 근거**: 측정 필요: clip당 feature 크기가 1-2 MB(30 s, fp32 추정)면 peak에서 8-9 clip분 약 8-18 MB다. (정적 추정) / 각 clip의 입력은 같은 함수로 같은 값이 만들어진다: 만드는 시점과 수명만 바뀐다.

#### SMW-13 · `_WhisperStep.begin`이 generate 호출마다 self-attention static cache 전체(약 367 MB)를 0으로 채운다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 gpu-inference · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:1258-1269; src/audioanalizer/pipeline/stages/stt_models.py:1331-1334`
- **내용**: `begin`이 `cache.self_attention_cache.reset()`을 부른다(1263). docstring대로 transformers의 reset이 keys와 values를 0으로 채운다. beam step은 64개 tensor x [5,20,448,64] fp16 = 약 367 MB를 호출마다 쓴다. 직전 호출이 실제로 쓴 위치는 보통 448 중 수십 개이다. cross 쪽 layer의 `cumulative_length.zero_()` loop(1264-1265)와 mask 재설정도 호출마다 돈다. → step이 직전 호출의 high-water mark(`written`의 최댓값에 capture warm-up이 쓴 위치를 더한 값: 1331-1332)를 기억한다. `begin`은 `reset()` 대신 각 layer의 `keys[:, :, :hw]`, `values[:, :, :hw]`만 0으로 채우고 `cumulative_length`를 0으로 돌린다. reorder가 bucket까지 옮기는 위치는 0뿐이므로 불변식(hw 이후는 모두 0)이 유지된다.
- **효과와 무손실 근거**: beam generate 호출당 GPU memset 367 MB가 약 50 MB(60 token 기준)로 줄어든다. 약 1.5-2.5 ms로 추정한다. meeting은 약 14회로 0.02-0.04 s, fleurs_ja는 0.1-0.15 s이다. 측정 필요. (정적 추정) / buffer는 할당 때 0이고 hw 이후 위치에는 아무것도 쓰이지 않으므로, [0, hw)만 0으로 채워도 전체를 채운 것과 buffer 상태가 같다.

#### SMW-19 · graph wrapper가 호출마다, step마다 같은 것을 다시 만든다 (cross closure 32개, 출력 객체, layer 검사)
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:1425-1452; src/audioanalizer/pipeline/stages/stt_models.py:1337-1348; src/audioanalizer/pipeline/stages/stt_models.py:1157-1165; src/audioanalizer/pipeline/stages/stt_models.py:1284-1286`
- **내용**: `active()`는 generate 호출마다 decoder 층 수만큼 `functools.wraps` closure를 만들어 `attn.forward`에 넣고 끝에서 지운다(1443-1452). `replay`는 step마다 `Seq2SeqLMOutput`을 import하고 같은 내용(같은 logits buffer, 같은 cache)의 객체를 새로 만든다(1338, 1348). `_reorder_self_attention`은 step마다 `StaticLayer`를 import하고 전 layer의 isinstance를 본다(1157-1165). `reorder`는 step마다 전 layer의 `is_initialized`를 본다(1285). → cross wrapper는 `_WhisperGraph`당 한 번 만들어 두고 `active()`는 `current`만 채우고 비운다(wrapper는 `current`가 비면 원래 forward로 간다). 출력 객체는 capture 뒤 한 번 만들어 재사용한다. static layer 판정과 초기화 여부는 cache 객체에 한 번 표시해 둔다.
- **효과와 무손실 근거**: step당 수십 µs, generate 호출당 0.1-0.2 ms이다. Whisper의 beam loop는 GPU에 묶여 있어(R88) 이득이 거의 없다. host에 묶인 DiCoW loop에서 0.01-0.02 s 수준이다. 주로 코드 정리이다. (정적 추정) / 같은 함수와 같은 객체 내용을 재사용할 뿐 연산과 순서는 그대로이다.

#### SML-11 · decode_rows 호출 안의 가장 긴 prompt로 step 길이를 한 번에 잡아 중간 재capture를 피한다
- **등급**: 영향 C · 정확성 E1 · 공수 M · 우선순위 P3 · 분류 redundant-work · 분석가 신뢰도 low · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:573-589; src/audioanalizer/pipeline/stages/stt_models.py:591-598; src/audioanalizer/pipeline/stages/stt_models.py:521-544`
- **내용**: `decode_rows`는 모든 prompt의 길이를 처음에 안다(583). 그런데 `_decode_group`은 자기 group의 n으로만 `_step`을 부른다(596). 뒤 group의 prompt가 64 position 경계를 넘게 길면 `_step`이 기존 step을 전부 pop하고 다시 capture한다(538-543): eager step 3회와 cache 재할당이다. → `decode_rows`가 호출 전체의 `max(lengths) + max_new_tokens`를 `_decode_group`에 넘겨 첫 capture를 그 길이로 한다. 단 오늘의 `next_group`을 길이만으로 미리 시뮬레이션해서 group 분할이 달라지지 않는 경우에만 적용한다(더 긴 cache는 `_row_cap`을 낮춰 앞 group의 행 수를 바꿀 수 있다).
- **효과와 무손실 근거**: 측정 필요: 피한 재capture 1회당 약 0.2-0.3 s(eager step 3회 추정). run당 재capture 횟수가 기록에 없다. 회의처럼 첫 group에 30 s chunk가 있으면 0이다. (측정 필요) / 분할이 같을 때만 적용하므로 달라지는 것은 앞 group이 더 긴 cache에서 돈다는 점뿐이다. 길이 불변성은 R101에서 bit 단위로 측정되었다. 시험으로 확인한다.

### 6.8.5 조건부 후보 (E3: 출력이 바뀔 수 있어 A/B 규칙으로 동등 이상이 증명될 때만)

#### SML-03 · SML-01로 줄어든 cache 메모리로 Granite 4행 step을 같은 CUDA 예산 안에서 돌린다
- **등급**: 영향 A · 정확성 E3 · 공수 S · 우선순위 X · 분류 gpu-inference · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:479-503 (_row_cap, next_group), 521-544 (_step), 461-464 (ALIGN, ROW_BUDGET)`
- **현재 동작**: `_row_cap`은 `1 + ROW_BUDGET // (length * per)`이고 832 position에서 Granite 한 행이 65 MiB라 3행에서 막힌다. 4행은 R102에서 메모리(+431 / +390 MB) 때문에만 기각되었다: 속도는 14 chunk 17.4 s -> 16.4 s, text는 one-at-a-time과 14/14였다.
- **제안**: SML-01 채택 뒤 `_row_cap`과 `next_group`을 실제(짧은) 길이로 계산한다. 576 position이면 행당 45 MiB라 cap이 4행이 되고, 4 x 576 x 81,920 B = 189 MB로 오늘의 3행 205 MB보다 작다. G 초과로 키울 때는 살아 있는 행만 옮기고, 살아 있는 행이 긴 길이의 cap(3)을 넘으면 초과분은 다음 group에서 다시 decode한다.
- **기대 효과**: R102 sweep의 3행 17.4 s 대 4행 16.4 s(-5.7 %)를 meeting의 Granite batch 11.95 s에 적용하면 약 0.6-0.7 s이다. FLEURS/LibriSpeech 같은 짧은 발화는 오늘도 cap이 4행(640 position)이라 같은 비율을 적용할 수 없다. (분석가 원추정: R102 sweep의 3행 대 4행 비율 -5.7 %를 적용하면 quick meeting의 Granite batch 11.95 s에서 약 0.7 s, fleurs_en_us와 ls_other의 Granite 구간에서 비슷한 비율이다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 행 수가 3에서 4로 바뀌면 batched kernel의 반올림이 바뀐다(R102: 4행에서 text 14/14, 평균 log-prob 차 1.0e-2). A/B 규칙을 통과해야만 채택할 수 있다.
- **잃을 수 있는 것**: text 변화 가능성(R102의 3행 채택 때 3건이 정규화 후 동일 범위에서 달라졌다). 4행이 모두 G를 넘는 드문 경우 재decode로 그 파일이 느려진다. SML-01이 선행되어야 하고 peak CUDA가 오늘보다 늘지 않는지 MB 단위로 확인해야 한다.
- **검증 방법**: opt-llm-sweep과 같은 14 chunk로 3행(832) 대 4행(576)의 시간, peak, text를 비교하고 quick suite A/B(각 set WER, cpWER, peak CUDA +0 MB 목표)를 돌린다.
- **선행 기록**: R102, R105 (4행은 메모리로 기각됨; 여기서는 그 메모리 사유가 없어진다) (검증: 기각 이력 있으나 새 각도)
- **검증 판정**: 사실 부분 확인 · 이득 타당 · 손실 가능 · 판정 조건부(E3). 산술은 맞다: 576 position이면 cap 4행, 4 x 576 x 81,920 B = 189 MB < 오늘 3행 205 MB. 다만 G=256(640 position)이면 210 MB로 오늘보다 5 MB 많다. 부정확한 점: 짧은 발화에서 실제 길이로 cap을 계산하면 384 position에서 6행까지 열리는데, R102는 4행까지만 쟀고 R105의 B=8은 text 14/18이었으므로 행 수 상한을 4로 명시해야 한다. 행 수가 바뀌면 avg_logprob이 최대 1e-2 수준으로 달라지고 text도 바뀔 수 있어(3행 채택 때 3건) 규칙 (1)은 A/B로만 통과한다. G 초과 시 재decode는 그 파일을 느리게 하고 구성을 또 바꾼다. SML-01 채택과 576 대 832 bit 동일 증명이 선행 조건이며, 14 chunk 비교(시간, peak MB, text) 뒤 quick suite A/B를 돌린다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 조건부(E3) · 손실 가능. 독립 추정: position당 40층 x 2 x 8 x 64 x 2 B = 81,920 B이다. 오늘 832 position은 cap = 1 + 167.77 MB // 68.16 MB = 3행, cache 3 x 832 x 81,920 = 204.5 MB이고, 576 position은 cap 4행, 188.7 MB(-16 MB)이다. R101 / R102 sweep에서 3행 17.3-17.4 s -> 4행 16.2-16.4 s(-5.7에서 -6.4 %)이고, 고정분(행별 prefill + encoder 약 4.3 s / 14 chunk)을 빼면 step loop 13.1 -> 12.1 s(-7.6 %)이다. meeting의 batch 11.95 s(12 chunk, 4 group -> 3 group)에서 11.95 x 5.7 % = 0.68 s 또는 loop 8.3 s x 7.6 % = 0.63 s로 0.6-0.7 s이다. 다른 항목은 Granite batch 시간이 기록에 없어 확인 불가이다. 산술은 맞지만 _row_cap을 짧은 길이로 계산하면 4행에서 멈추지 않는다: 512 position에서 167,772,160 / 41,943,040 = 4.0이라 cap이 5행, 384에서는 6행이 된다. R102는 4행까지만 쟀고 R105의 B=8은 text 14/18이었으므로 행 수 상한 4를 명시해야 한다. 행 수 3 -> 4는 avg_logprob을 확실히 바꾸고(R102: 최대 1.0e-2, 규칙의 rel 1e-6 밖) text도 바꿀 수 있어(3행 채택 때 3건, Qwen3-ASR은 R110에서 실제 오류 1건) A/B로만 통과한다. 손실은 decode 도중에 cache를 키우는 경로에 있다: 살아 있는 행을 옮기려면 옛 4 x 576(189 MB)과 새 3 x 832(204 MB)가 함께 살아 393 MB, 오늘보다 +189 MB가 되는데 Granite 구간의 여유는 90-171 MB이다(fleurs_en_us 4804, ls_other 4797, meeting 4836 MB). 먼저 해제하면 다시 decode해야 해서 그 파일이 느려지고 R99의 '옛 graph를 새 capture 전에 해제' 순서도 지켜야 한다. G를 넘는 행은 주로 반복 runaway decode이므로 그런 파일이 손해를 본다. sparse part 6개도 3 + 3에서 4 + 2로 구성이 바뀐다. 선행 조건: SML-01(내 목록에 없어 확인 불가)의 채택, 576 대 832의 행 수별 bit 동일(R101의 64 대 256 선례), 14 chunk 비교(시간, peak MB, text), 그리고 peak CUDA +0 MB를 목표로 한 quick suite A/B이다.

#### SML-02 · batched step에서 먼저 끝난 행에 다음 prompt를 채워 넣는다 (group의 step 수가 최장 행에 묶이는 낭비 제거)
- **등급**: 영향 A · 정확성 E3 · 공수 L · 우선순위 X · 분류 batching · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:591-622 (_decode_group), 403-433 (begin_rows, load_row, fill_spare), 354-370 (step), 624-635 (_rows)`
- **현재 동작**: `_decode_group`은 group의 모든 행이 끝날 때까지(617 `step.live[:b].any()`) 고정 행 수의 step을 replay한다. 먼저 EOS에 닿은 행은 pad token으로 계속 계산된다(364). group의 step 수가 max(t_i)이므로 Σ(max - t_i) 행-step이 버려진다. quick meeting에서 Granite 한 batch 11.95 s 중 prefill(R105 기준 chunk당 약 0.3 s x 12)을 뺀 약 8 s가 replay다.
- **제안**: 행 j가 끝나면 대기 중인 다음 prompt를 지금과 같이 단독 `generate(max_new_tokens=1)`로 prefill한다. 공유 `wpos`=w에 대해 K/V를 `[j, :, w-n_j:w]`에 우측 정렬로 복사하고, `mask[j]`를 0으로 지운 뒤 그 구간만 켜고, `pos[j]`, `live[j]`, `tok[j]`를 `load_row`와 같은 식으로 넣는다. 조건은 w >= n_j이고 w + 예비 R <= length다. 안 되면 모든 행이 끝난 뒤 `begin_rows`로 새 epoch를 시작한다. 행별 시작 step을 기록해 `_rows`가 행별 구간을 자른다. 예비 R 안에 끝나지 못한 행은 버리고 다음 epoch에서 처음부터 다시 decode한다.
- **기대 효과**: 절약은 group의 step 수(Σ max_g 대 Σ t_i / 행 수)에서 나온다. replay 약 8.2 s(11.95 s - chunk당 0.31 s x 12)의 20 %가 상한 약 1.6 s이고, 여유 position 제약과 route 끝의 빈 행을 감안하면 0.5-1.2 s로 본다. 낭비율은 저장된 n_tokens로 GPU 없이 먼저 계산할 수 있다. (분석가 원추정: 측정 필요. token 수 변동계수 0.3을 가정하면 3행 group의 max는 평균의 약 1.25배라 행-step의 약 20 %가 낭비이고, replay 8 s에서 최대 약 1.6 s(quick meeting)다. 실제 낭비율은 저장된 `LlmTranscript.n_tokens`로 GPU 없이 Σ_g rows x max_g 대 Σ t_i로 계산된다.; 근거 유형: 측정 필요)
- **무손실 근거**: 행의 동반 행과 cache 내 위치가 바뀌어 batched kernel의 반올림이 지금 arm과 달라질 수 있다(R102가 받아들인 것과 같은 종류: 3행에서 text 14/14, log-prob 차 4.3e-3). A/B 규칙으로만 채택할 수 있다.
- **잃을 수 있는 것**: text가 바뀔 수 있다(R102에서 FLEURS en 2건, ls_other 1건이 정규화 후 동일한 범위에서 달라졌다). 예비 R을 넘겨 다시 decode하는 행이 있으면 그 파일은 느려진다. SML-01의 짧은 cache와 여유 position을 두고 충돌하므로 둘 중 하나를 고르거나 함께 조정해야 한다. peak CUDA는 그대로다(prefill은 지금도 step이 있는 상태에서 돈다).
- **검증 방법**: 먼저 로그의 n_tokens로 낭비율을 계산해 진행 여부를 정한다. router fake 시험(재충전이 one-at-a-time과 같은 segment, 호출, 경고를 내는지)과 tiny Qwen3 float64 시험(재충전된 행의 token이 단독 decode와 같은지)을 넣고 quick suite A/B(WER, 출력 그룹, peak CUDA)를 돌린다.
- **선행 기록**: R100, R102, R107 ("batching rows is the remaining lever"); R106은 replay 순서만 바꾼 다른 시도다 (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 가능 · 판정 조건부(E3). 끝난 행이 pad token으로 group 끝까지 계산되는 것은 맞다(364, 617). 구현 함정: load_row는 cumulative_length를 n으로 채우므로 재충전에는 공유 write 위치 w를 써야 하고, cache가 n+448이라 재충전 행은 448 token을 보장받지 못해 '예비 R 초과 시 폐기 후 재decode'가 생기며 그 파일은 느려진다. 동반 행과 cache 내 offset이 바뀌므로 지금은 E3이다. 다만 같은 행 수의 step에서 한 행의 bit가 동반 행 내용과 정렬 offset에 무관함이 실모델로 증명되면 E1로 올라가므로 이 불변성 시험을 가장 먼저 한다. SML-01(짧은 cache), SML-03과 여유 position을 두고 충돌하므로 셋을 함께 설계해야 한다. 채택은 router fake 시험, 실패 batch의 fallback 유지, quick suite A/B(WER, 출력 그룹, peak CUDA)를 통과한 뒤에만 한다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 조건부(E3) · 손실 가능. 독립 추정: meeting의 replay는 11.95 s - prefill 12 x 0.31 s(R105: (2.0 + 3.5) / 18) - capture 약 0.3 s = 약 7.9 s이다. token 수의 CV를 0.3으로 두면 오늘은 4 group x E[max3] = 4 x 1.25μ = 5.0μ step이고, 순서대로 채우는 방식은 12μ / 3 = 4μ에 꼬리 약 0.35μ를 더한 4.35μ라 13 % = 약 1.0 s가 준다(꼬리 없는 상한 20 % = 1.6 s, CV 0.5면 약 1.6 s). meeting 0.6-1.6 s(75 s의 0.8-2 %)로 보며, 4행으로 도는 fleurs_en_us와 ls_other는 각 0.5-1.0 s로 추정하지만 근거 수치가 없어 suite 합 1.5-3.5 s는 확인 불가이다. Qwen3-ASR은 BATCH_AHEAD = 1이라 이득이 0이다. 제안의 '예비 R 안에 못 끝나면 폐기 후 재decode'는 오늘보다 느린 파일을 만든다. length = _aligned(n + 448)이라 한 step만 지나도 재충전 행에 448 token을 보장할 수 없으므로 모든 재충전이 투기적이고, 예컨대 100 token chunk 11개에 200 token chunk가 10번째로 오면 오늘 500 step인 것이 폐기와 재decode로 650-710 step이 된다. 폐기 대신 cache가 찰 때 살아 있는 행의 K/V를 앞으로 옮기고 wpos를 되돌리는 compaction을 쓰면 순서대로 채우는 schedule의 step 수가 오늘의 group schedule을 넘지 않는다(group g 이전 작업이 T_g까지 끝난다는 귀납). 이 상태 이동은 SML-01의 성장과 같은 원시 연산이라 둘을 함께 설계해야 한다. 정확성은 같은 행 수 kernel에서 한 행의 bit가 동반 행 내용과 cache offset에 무관해야 E1이 되는데, R101이 보인 것은 끝쪽 길이 불변뿐이고 offset 이동(softmax와 attention x V 합의 묶임 변화)은 재지 않았다. 오늘도 offset n - n_j가 group마다 다르지만 시험 허용오차가 abs 1e-6(R100)이라 증명이 아니다. R102에서 반올림만으로 text 3건이 바뀐 전례가 있으므로 이 불변성 시험을 MSI에서 먼저 하고, 깨지면 전체 A/B 없이는 채택 불가이다. 더 복잡한 loop에서 예외가 나면 _greedy_failed가 그 batch를 padded generate(R105: text 13-15/18, +106 MB prefill)로 보내고 모델 수명 동안 graph를 끄므로 실패 경로의 손실이 오늘보다 크다. w보다 긴 prompt는 넣을 수 없고 긴 prompt가 row cap을 4 -> 3으로 낮추는 next_group의 판단도 epoch 안에서 재현해야 한다. peak CUDA는 대기 prefill cache를 하나만 들 때에만 오늘과 같고, router의 12개 단위 batch 경계와 절반 줄이기 fallback은 그대로 두어야 한다.

#### SMW-06 · [E3] sampling attempt가 모두 seed 0으로 시작해 temperature 사이의 sample이 강하게 상관된다
- **등급**: 영향 C · 정확성 E3 · 공수 XS · 우선순위 X · 분류 numerics · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:1122-1145; src/audioanalizer/pipeline/stages/stt_models.py:1864; src/audioanalizer/pipeline/stages/stt_models.py:976; src/audioanalizer/pipeline/stages/stt_models.py:2024-2047`
- **현재 동작**: `_seeded`가 temperature > 0인 generate마다 CPU와 CUDA generator를 `WHISPER_SAMPLE_SEED = 0`으로 다시 seed한다(1138-1140, 1144). 한 ladder의 다섯 temperature가 같은 난수열을 쓴다. 분포만 temperature로 달라지므로 0.2에서 loop에 빠진 경로를 0.4가 비슷하게 따라갈 가능성이 높다. R75는 seed 도입 뒤 FLEURS ta_in 39 발화의 sampling fallback이 22회에서 34회로 늘었다고 기록한다(다른 변경과 섞여 있어 정황일 뿐이다).
- **제안**: seed를 `WHISPER_SAMPLE_SEED + WHISPER_TEMPERATURES.index(temperature)`로 준다. clip과 attempt마다 결정적이라는 성질은 유지된다. `_seeded`에 seed 인자를 추가하고 `_generate_many`가 temperature의 index를 넘긴다.
- **기대 효과**: 측정 없이는 부호를 알 수 없다. ladder가 한 단계 일찍 끝나면 decode 1회(약 1.3-1.5 s)를 벌지만 반대로 늘 수도 있고, meeting의 9.14 s 호출은 언어가 틀린 decode라 seed와 무관하게 여섯 번 모두 실패할 가능성이 크다. (분석가 원추정: 측정 필요. 줄어든 attempt 하나가 decode 한 번(meeting의 실패 호출 기준 약 1.3-1.5 s)이다. ladder가 일찍 통과하면 속도와 text 품질이 함께 좋아질 수 있으나 방향은 A/B로만 알 수 있다.; 근거 유형: 측정 필요)
- **무손실 근거**: E3이다. 0.4 이상의 attempt가 다른 난수열을 쓰므로 fallback이 일어난 chunk의 text가 바뀐다. 0.0과 0.2의 결과는 그대로이다.
- **잃을 수 있는 것**: fallback chunk의 출력이 바뀌므로 규칙 (1), (2)를 A/B로 증명해야 한다. 상관이 실제로 실패를 늘리는지는 미확인이다. 나빠지면 버린다.
- **검증 방법**: FLEURS ta_in 39 발화와 quick suite에서 ladder 깊이, sampling fallback 수, WER/CER, wall을 seed 방식별로 비교한다. 재실행 결정성 test(test_stt.py:1283)를 유지한다.
- **선행 기록**: R75(seed 도입, 채택). attempt별 seed는 기록에 없다. (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 가능 · 판정 조건부(E3). _seeded가 temperature > 0인 generate마다 seed 0으로 다시 맞춘다는 것은 맞다. 그러나 제안식 SEED + WHISPER_TEMPERATURES.index(t)는 0.2에 index 1을 주므로 '0.2의 결과는 그대로'라는 주장은 틀리다(그렇게 하려면 index - 1이어야 한다). _generate_many는 DiCoW도 쓰므로 speaker_stt의 fallback도 바뀐다. fallback이 일어난 모든 chunk의 text가 바뀌고, decode_with_fallback은 실패한 attempt 중 logprob 최고를 남기므로(2046-2047) alternative-language rescoring의 승자와 언어 label까지 뒤집힐 수 있다. 속도 최적화가 아니라 부호를 모르는 품질 변경이며 R75의 22 -> 34는 finding도 인정하듯 다른 변경과 섞인 정황이다. 상관의 세기는 torch의 sampling 구현에 달려 있어 확인 불가다. fallback이 있는 항목(ta_in 39 발화, meeting, fleurs_ja)에서 ladder 깊이와 WER/CER을 A/B로 보기 전에는 계획에 넣을 수 없다.

### 6.8.6 기각 · 중복

- **SMW-04 · [E3] Whisper chunk 2개를 묶은 beam search: step 하나만 유지하고 self-attention cache를 줄여 R87의 +1.2 GB를 없앤다** (`src/audioanalizer/pipeline/stages/stt.py:2200-2209; src/audioanalizer/pipeline/stages/stt_models.py:1612-1640; src/audioanalizer/pipeline/stages/stt_models.py:1387-1402; src/audioanalizer/pipeline/stages/stt_models.py:1860-1862`): encoder는 clip별로 따로 돌리고(`_encode`: encoding bit 동일), 두 hidden state를 `torch.cat`하여 temperature 0 decode만 `_generate_many`(10행, group 5)로 묶는다. 이후는 clip별 `_finish(first=...)`로 자기 encoding에서 score, timing, fallback을 한다(1633-1637에서 `_encode_many`만 뺀 형태). 메모리: (a) route 동안 10행 step만 유지하고 홀수 마지막 chunk는 encoding을 복제해 같은 step에서 돌린다. (b) 묶음용 `max_cache_len`을 192 정도로 줄이고(10행 약 315 MB), 그 길이에 닿는 decode는 일반 generate로 다시 한다. (c) SMW-02의 cross 공유를 쓴다. 순증은 약 190-300 MB가 된다. **기각 사유**: 2차 의견에서 불허. R87의 사실(token 14/14, 1.10x/1.46x, +1.2 GB)과 367 + 246 MB 산수는 맞다. 그러나 메모리 계산이 불완전하다: 10행 step의 reorder graph pool(R89: 5행에서 322 MB)이 행 수에 비례해 느는 것을 빼놓았고(확인 불가, 측정 필요), 10행 step만 두면 단독 decode(alternative-language decode, sparse part, chunk 1개인 짧은 파일)가 1.37-1.82x 느려져 규칙 (3)을 깬다. 5행 step을 함께 두면 cache 192에서도 +350 MB 이상이라 +5 %를 넘는다. cache 길이 448 -> 192는 eager softmax의 길이를 바꾸므로 단독 decode까지 포함한 모든 Whisper 출력의 bit 검증이 따로 필요하고, 192에 닿은 decode를 일반 generate로 다시 하면 graph 경로와 반올림이 달라진다. 10행 kernel은 near-tie beam을 뒤집을 수 있다(R77의 1/39 선례). A/B 전에 opt-wbatch 형식으로 max_memory_allocated(reorder pool 포함)와 단독 decode 시간부터 재야 하며, 통과 가능성은 낮게 본다. / 2차: R87의 사실은 맞지만 제안된 형태는 어느 변형도 규칙 (3)과 (4)를 함께 지키지 못한다. 두 step을 다 두면 +315 MB(10행 x 192 self) + 246 MB(둘째 입력의 cross) = +561 MB로, Whisper 구간이 peak인 fleurs_ja(가중치 2944 + beam step 613 + sampling step 319 + reorder pool 약 322 = 약 4.2 GB, 실측 4166 MB)의 13 %이다. 10행 step만 두면 +194 MB(4.7 %)에 10행 reorder graph pool 증가분(R89: 5행 322 MB, 10행은 미측정)이 더해지고, 짝 없는 beam decode(stt.py:1042의 대체 언어 decode, sparse part, chunk 1개인 짧은 파일)가 1.37-1.82배 느려진다. 채택된 최적화와도 충돌한다: _last_encoding은 clip 하나만 기억하므로(R67) chunk i+1을 먼저 encode하면 chunk i의 대체 언어 decode가 encoder를 다시 돈다(약 220 ms). 192 token에 닿은 temperature 0 decode는 일반 generate(graph 없이 약 2배 느리고 static cache 경로와 반올림이 다르다)로 다시 해야 해서 runaway chunk가 있는 파일이 확실히 느려진다. cache 448 -> 192는 eager softmax 길이를 바꾸는데 Whisper에서는 bit 동일이 증명된 적이 없고(R101은 LLM의 sdpa 경로), 10행 kernel은 near-tie beam을 뒤집을 수 있다(R77 1/39, R87의 4-stack 5/6). 계획에는 구현이 아니라 측정 항목으로만 남길 수 있다: 10행 / 192에서 reorder pool을 포함한 max_memory_allocated와 10행 step에서의 단독 decode 시간을 재고, 둘 다 통과하면 conditional-E3로 다시 올린다.
- **SMW-05 · [E3] 깊은 fallback ladder의 남은 temperature를 beam step의 5행으로 한 번에 sampling한다** (`src/audioanalizer/pipeline/stages/stt_models.py:2024-2047 (ladder); 1664-1673 (attempt); 1831-1870 (_generate_many); 1127-1145 (_seeded); 1378-1402 (step key = (batch_size, encoder 길이, group))`): 0.2까지는 지금대로 한다(얕은 ladder의 비용 불변). 0.2도 실패하면 0.4-1.0의 네 temperature를 같은 encoding 위의 sampling generate 한 번에서 4행 + 여분 1행으로 decode한다. 한 입력의 5행이므로 `active(group=5)`의 (5, 1500, 5) key, 곧 beam step을 그대로 쓴다(새 capture와 새 메모리 없음). 행별 temperature는 `scores / T[:, None]` logits processor로 준다. 행마다 `_score`를 하고 지금과 같은 순서 규칙(처음 통과한 temperature, 없으면 2046-2047의 선택)을 적용한다. **기각 사유**: 손실 확실. 코드 사실(ladder 2038-2045, num_beams=1/top_k=0 1845, seed 0)은 맞다. '새 capture와 새 메모리 없음'은 router Whisper의 beam 5에서만 성립할 수 있고(key (5,1500,5), generate가 넘기는 batch_size가 5인지는 확인 불가), 같은 decode_with_fallback을 쓰는 DiCoW(beam 1, config.py:133)에서는 새 step capture와 MAX_STEPS=3 축출이 생기므로 DiCoW를 제외해야 한다. 손실은 확실하다: fallback이 0.4 이상으로 가는 chunk의 sample, 채택 attempt, avg_logprob이 바뀌어 다른 언어 decode의 승패(STT_LANGUAGE_OVERRIDDEN)가 뒤집힐 수 있고, 0.4-0.8에서 끝나던 ladder는 5행 x 최장 행만큼 느려진다(fleurs_ja처럼 fallback이 많은 항목). 가장 강한 반론은 모든 temperature가 실패하는 clip일수록 고온 sample이 token 한도까지 길어져 batch 시간이 최장 행에 묶인다는 점이다. 먼저 ladder 깊이 histogram, attempt별 token 수와 1행 step 시간을 로그로 재고, 그 뒤에만 항목별 A/B(WER/CER, wall, fallback 수)로 판단한다.
- **SMW-10 · [E3] DiCoW의 window별 score pass와 timing pass(64회)를 batch의 두 forward로 묶는다** (`src/audioanalizer/pipeline/stages/stt_models.py:1627-1640,1664-1669,1677-1680,1932-1970`): batch의 B개 first decode를 오른쪽에 `<|endoftext|>`로 padding하여 teacher-forced forward 한 번으로 채점한다(decoder는 causal이라 padding 앞 위치는 padding에 의존하지 않는다). 행별 slice로 logp, no_speech를 지금 식대로 구한다. 실패한 window만 지금의 clip별 fallback으로 간다. timing pass도 남은 window를 eager batch 한 번으로 돌리고 hook이 `w[i, hs]`를 행별로 집는다. **기각 사유**: 손실 확실. window마다 score pass와 timing pass가 따로 도는 것, 4 batch 32 window(R131)를 확인했다. 64회는 상한이다. silent window는 timing pass가 없고 fallback이 돌면 더 늘어난다. E3가 맞다. batch kernel의 fp16 반올림(R87: logprob이 4번째 자리에서 모두 다름, R125 class (c))으로 avg_logprob과 word 확률 같은 수치 출력은 확실히 바뀐다. avg_logprob -1.0과 no_speech 0.6 판정이 뒤집히면 fallback ladder가 달라져 text가 바뀔 수 있다. DTW 입력 weight의 반올림으로 word 경계가 20 ms 단위로 움직일 수 있다(R85의 선례). 이 word들이 1차 결과를 대체하므로 segment와 화자별 지표까지 번진다. 출력 동일 규칙은 어떤 guard로도 지킬 수 없으므로 A/B 규칙(meeting WER / cpWER +0.30 이내, 출력 차이 목록 제시)으로만 채택할 수 있다. 구현 주의: padding 행의 weight는 행 자신의 길이로 잘라서 DTW에 넣어야 한다. 먼저 DiCoW `_score`의 호출당 synchronize 시간을 잰다.

- SML-07 · Whisper processor를 run 안에서 재사용한다 (두 번째 Whisper load의 WhisperProcessor.from_pretrained 제거) → **LGP-10**에 병합(같은 변경).
- SMW-08 · `WhisperProcessor.from_pretrained`가 같은 repo에 대해 load마다 반복된다 (R26: 0.24 s) → **LGP-10**에 병합(같은 변경).

## 6.9 speaker_stt (DiCoW) · align

### 6.9.1 알고리즘 분석

**[SPK] speaker_stt (DiCoW) · align**

**SPK: speaker_stt (DiCoW)와 align의 알고리즘 분석**

기호: T 오디오 초, S 화자, D diarization 구간, N STT 세그먼트, W 단어, M DiCoW 창, F 타 언어(foreign) 병합 구간.

**speaker_stt.py**

- `SpeakerStt.__call__` (402-446): 실행당 1회. 게이트는 화자 집합 O(D), `speaker_changes_per_min` O(D log D), 언어 share O(N) 순서다. 통과하면 DiCoW를 load(0.94-1.10 s [R131])하고 `_transcribe` 뒤 모델을 버린다. 교체 단계의 `_diarized`(438, 590-591)는 세그먼트마다 diar를 앞에서부터 훑어 O(N·D)로 초선형이다.
- `_transcribe` (460-517): `_first_index` O(W log W) 1회 [R124], 화자별 span 추출 O(S·D), `speaker_windows`는 화자당 O(D_s log D_s + M_s·D_s), 창별 `near`는 numpy O(M·D)다. 후처리는 창당 단어 수에 선형이나 `_inside`(594-596)가 단어마다 길이 F 리스트를 새로 만들고, `join_letters`는 매칭 없는 한 글자 run 길이 L에 대해 최악 O(L³)번 `word_key`를 부른다.
- `_decode_windows` / `Dicow` (269-359, 533-579): M개 창을 길이 내림차순으로 8개씩 묶는다. batch마다 log-mel(CPU, 다음 batch 것은 worker thread [R128]), FDDT 인코더(창 길이와 무관하게 30 s 패딩된 [B,1500,1280] × 32층), batch greedy decode를 한 뒤 창별로 teacher-forced pass 2회(`_score`: timestamp 포함 채점, eager 단어 시간)와 DTW를 돈다. 비용은 O(M)이고 상수는 1500² attention이 지배한다: meeting 32창에서 인코더 5.08-5.20 s / 7.02 s [R131]. CPU 쪽은 가볍다.

**1차 전사 중 DiCoW 교체 뒤에 남는 것**

- 통째로 남는 것: 타 언어 세그먼트(`others`, 437), diar와 전혀 겹치지 않는 영어 세그먼트(`untouched`, 438).
- 교체되는 영어 세그먼트에서 남는 것: 게이트용 단어 수(416), `_first_index`가 읽는 단어 `text`와 `start_sec`(±`format_max_shift_sec` 최근접 차용, 약어 결합), `foreign` 구간(467-468).
- 버려지는 것: 단어 `end_sec`, `confidence`, 세그먼트 경계, `avg_logprob`, `no_speech_prob`, `model`.

**실행 여부를 언제 알 수 있는가**

- 탈락 조건(backend, `min_speakers`, `min_changes_per_min`)은 diarization 직후에 확정된다.
- 통과는 1차 디코드의 언어별 단어 수(정렬 뒤 `len(s.words)`)가 있어야 하므로 1차 pass 전에는 정확히 알 수 없다. `_run_routes` 뒤의 추정으로 투기적 preload만 가능하다.

**align.py**

- `align_segments` (344-360): 세그먼트당 한 번 분기한다. 화자가 이미 있는 세그먼트(DiCoW)는 O(단어 수)다.
- 규칙 1 `_assign_words` (194-215): 단어마다 `_overlap_by_speaker`가 D개 전부를 훑어 **O(W·D)**다. 노트북 프로필 60분(cProfile, 참고용)에서 8,167 × 약 720 = `_overlap` 5.88백만 회, 누적 4.37 s로 align 4.46 s의 98 %다. 겹침 없는 단어의 `nearest_speaker`와 미해결 동률의 `_best_match`도 각각 O(D)다. `_break_tie`는 동률마다 단어 리스트 slice를 복사한다.
- 규칙 2 `_absorb_short_runs` (260-293): 흡수 한 번마다 `_runs`부터 다시 시작한다. 짧은 run × 이웃마다 `_cover_ratio`가 O(D)로 그 화자 구간을 뽑아 `union_spans`로 다시 정렬·병합한다(O(D + D_s log D_s)). 짧은 run 수 × D의 초선형 항이다.
- 규칙 4 `_wordless_speaker` / `_speech_shares`: 단어 없는 세그먼트마다 O(D + k log k)이고, `Align.__call__`(67-69)이 미배정 세그먼트에 한 번 더 계산한다.
- 마지막 정렬은 O(N log N)이다.

**요약**

- DiCoW가 돈 영어 회의에서 align은 O(W)에 가깝다. 초선형 항은 model-free, 비영어 다화자, 게이트 탈락 파일에서 드러난다.
- 정확한(E1) 해법은 시작 정렬 + end 누적 최대 + bisect 색인 하나로, 위 스캔 전부에 쓰인다.
- GPU 쪽 남은 여지(인코더 패딩 절단, teacher-forced pass batch화)는 모두 E3이며 A/B 없이는 채택할 수 없다.
- 메모리: DiCoW 구간은 약 2.9 GB로 실행 피크(5.16 GB)의 원인이 아니다 [R131].

### 6.9.2 후보 요약표

| ID | 제목 | 상태 | 영향 | 정확성 | 공수 | 우선순위 | 기대 효과 |
|---|---|---|---|---|---|---|---|
| SPK-01 | align 규칙 1의 `_overlap_by_speaker` 전수 스캔 O(W·D)를 시작 정렬 + end 누적 최대 + bisect 색인으로 대체 | 채택 후보 | A | E1 | S | P0 | quick meeting과 quick suite는 0이다. 60분 model-free align 4.46 s(cProfile, 실제 약 2.3-3.4 s 추정)가 0.1 s 안팎이 되어 전체 74 s의 3-5 %가 준다. 비영어 100분 회의는 15… |
| SPK-05 | speaker_stt 교체 단계의 `_diarized` 전방 스캔 O(N·D)를 end 누적 최대 + searchsorted 한 번으로 대체 | 채택 후보 | B | E1 | XS | P1 | quick meeting(N 약 100, D 약 150-200)에서는 약 1 ms로 측정 불가 수준이다. 100분 회의에서 N·D/2 약 3백만 generator step x 약 0.1 us = 0.2-0.5 s(정적 추정, 미측정)이고 3시간 파일… |
| SPK-06 | `nearest_speaker`의 전수 `_gap` 스캔을 색인 후보(±max_gap) 안의 같은 루프로 축소 | 채택 후보 | B | E1 | XS | P1 | quick suite는 0이다. 100분 비영어 회의에서 겹침 없는 단어 450개 × D 3,000 × 약 0.25 µs = 0.3 s 안팎(가정 기반, 미측정)이다. 합성 60분 프로파일에서는 `nearest_speaker`가 상위 목록에 없어(0… |
| SPK-04 | align 규칙 2의 `_cover_ratio`: 호출마다 화자 구간 추출 O(D) + `union_spans` 재정렬을 화자별 병합 구간 캐시 + bisect… | 채택 후보 | B | E1 | S | P1 | quick suite는 0이다. 호출당 약 0.4 ms(D 3,000: 목록 생성 0.18 ms + 정렬·병합 + 합)는 타당하지만 호출 수가 미측정이다: `_cover_ratio`는 run이 2개 이상인 세그먼트의 짧은 run에서만 불리고 재시작은… |
| SPK-08 | DiCoW load(0.94-1.10 s)를 `_align_untimed` 구간에 투기적으로 겹치기: diar-only 게이트는 확정, 언어 share는 추정 | 채택 후보 | B | E1 | M | P2 | meeting에서 0.2-0.7 s로 본다(load 0.94-1.10 s 중 GIL을 놓는 가중치 read/cast/copy 부분만 겹친다). `_align_untimed` 직전에 시작하면 aligner load 1.38 s와 두 구성이 dtype … |
| LGP-14 | DiCoW release의 `empty_cache`는 피크를 낮추지 않는다: 여유가 확인되면 생략한다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | release 1회의 empty_cache 몫(0.15 s 이하)과 tail 모델 할당의 cudaMalloc 일부다. 측정 필요다. |
| SPK-09 | `_to_stt_rate(ctx.audio, ctx.sample_rate)`가 stt와 speaker_stt에서 각각 호출된다: 16 kHz float32가 아… | 채택 후보(검증 미완) | C | E0 | XS | P2 | 조건부다. 조건이 성립하면 파일 전체 `resample_poly` 1회와 임시 배열 T × 16,000 × 4 B가 사라진다. 성립하지 않으면 0이다. 측정 필요(ingest 뒤의 `ctx.sample_rate`와 `ctx.audio.dtype`). |
| SPK-12 | timestamp 경로의 채점 `_score`가 계산해 CPU로 옮긴 `token_probs`를 곧바로 버린다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 시도당 softmax 1회(약 200 × 5만 원소), kernel 몇 개, device→host 복사 1회가 준다. meeting 32창에서 수 ms다. |
| SPK-13 | `_inside`가 단어마다 foreign 시작 리스트를 새로 만든다 (O(F)/단어) | 채택 후보(검증 미완) | C | E0 | XS | P2 | meeting(F는 10 이하, 단어 약 900개)에서 1 ms 미만이고, 100분 회의(F≈60, W≈15,000)에서 30-40 ms로 추정한다. |
| SPK-10 | DiCoW 첫 batch의 log-mel은 main thread에서 직렬로 만든다: processor load 직후 worker에 넘겨 가중치 load와 겹치기 | 채택 후보(검증 미완) | C | E1 | S | P2 | meeting에서 약 0.1 s(R128에서 유도)다. load와 GIL을 나눠 쓰므로 실측이 필요하다. |
| SPK-11 | `_best_match`와 `_speech_shares`의 O(D) 스캔도 같은 색인으로 좁히고, `Align.__call__`의 `_speech_shares`… | 채택 후보(검증 미완) | C | E1 | S | P2 | 호출당 O(D)가 O(log D + k)로 준다. 호출 빈도가 낮아 보통 수 ms이고, wordless 세그먼트가 많은 설정에서만 의미가 있다(측정 필요). |
| SPK-14 | speaker_stt 미세 정리: `canonical_lang` 4회 통과, `word_key` 중복, `join_letters`의 O(L³), `_window… | 채택 후보(검증 미완) | C | E0 | S | P2 | 100분 회의에서 합쳐 수십 ms, meeting에서 수 ms다(단어당 약 1-2 µs × W, 세그먼트당 약 1 µs × 4N). |
| SPK-15 | align 미세 정리: `_break_tie`의 slice 복사, 단일 화자 `_top_speakers` 지름길, `_absorb_short_runs`의 처음부… | 채택 후보(검증 미완) | C | E1 | S | P2 | 단어당 약 0.5 µs와 동률당 slice 비용이 준다. 60분 비DiCoW 파일에서 수 ms-수십 ms다. |
| SPK-02 | [E3, A/B 필수] DiCoW 인코더 입력을 batch의 가장 긴 창 길이로 절단 (지금은 모든 창을 30 s로 패딩해 1500프레임 전부 인코딩) | 조건부(E3) | A | E3 | M | X | 인코더 5.1 s(4 batch × 약 1.28 s)에서 길이 내림차순 batch의 T가 1.0 / 0.45 / 0.22 / 0.1 정도라면 선형 비용만으로 1.5-2.8 s가 줄 수 있다(창 길이 분포 미측정). 단, graph decode의 ke… |
| SPK-07 | [E3, A/B 필수] DiCoW 창별 teacher-forced pass 2회(채점, 단어 시간)를 batch 단위로 묶기 | 조건부(E3) | B | E3 | M | X | quick meeting 0.1-0.4 s로 본다(미측정). 4 batch 7.02 s에서 인코더 5.08-5.20 s를 뺀 1.82-1.94 s 안에 greedy generate 4회, DTW와 median 32회(large-v3에서 21.6 ms… |
| SPK-03 | [E3, 기본 불허] DiCoW가 교체할 영어 세그먼트의 forced alignment 생략: 1차 단어 시간은 `borrow_format`의 ±1 s 최근접 … | 기각 | B | E3 | L | - | 상한은 정렬 21회 2.08 s 중 영어 Granite 세그먼트 몫 약 1.3-1.8 s다(비영어 3건 때문에 aligner load 1.38 s는 남는다). 그러나 `untouched` 판정에 정렬 결과가 필요해 실제로 건너뛸 수 있는 세그먼트를 … |
| LXS-01 | align의 화자 배정이 단어마다 diar 세그먼트 전체를 선형 주사한다(O(W·D)): 정렬 인덱스로 후보만 주사 | 중복 | A | E1 | M | - | quick suite는 0이다(영어 회의는 align.py:348-351 분기, 나머지는 W·D가 수천 회 수준). 60분 model-free의 4.46 s는 cProfile 값이라 실제는 약 2.3-3.4 s로 보이며 그 대부분이 사라진다. 비영어… |
| LGP-05 | DiCoW를 aligner의 alignment loop 동안 thread에서 미리 올린다 | 중복 | B | E1 | M | - | 최대 1.10 s가 아니라 0.2-0.7 s로 본다: DiCoW load 0.94-1.10 s 중 transformers 구성과 processor는 GIL을 잡고(R26), aligner 호출의 고정 79-108 ms도 host 쪽일 가능성이 커서(… |

상태별: 채택 후보 5, 채택 후보(검증 미완) 8, 조건부(E3) 2, 기각 1, 중복 2 (합계 18)

### 6.9.3 채택 후보 상세 (영향 S · A · B)

#### SPK-01 · align 규칙 1의 `_overlap_by_speaker` 전수 스캔 O(W·D)를 시작 정렬 + end 누적 최대 + bisect 색인으로 대체
- **등급**: 영향 A · 정확성 E1 · 공수 S · 우선순위 P0 · 분류 algorithmic-complexity · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/pipeline/stages/align.py:109-116, 142-152, 194-215, 344-360`
- **현재 동작**: `_assign_words`가 단어마다 `_overlap_by_speaker(w.start_sec, w.end_sec, diar)`를 부르고, 이 함수는 `for d in diar:`로 D개 전부에 `_overlap`을 계산한다(W·D). 노트북 프로필 60분(cProfile, 참고용)에서 8,167회 × 약 720구간 = `_overlap` 5,881,263회, 누적 4.366 s로 align 4.461 s의 98 %이고 20→60분 비율은 8.7(이차)이다. DiCoW가 돈 영어 회의는 348-351행이 규칙 1을 건너뛰므로, 이 비용은 model-free, 비영어 다화자, `target_speaker.backend: none`, 게이트 탈락 파일에서 생긴다.
- **제안**: `align_segments` 진입 시 색인을 한 번 만든다: `order = sorted(range(D), key=start)`(stable), `starts[k]`, `max_end[k]`(order[0..k]의 end 누적 최대), `rows[i] = (start, end, speaker)`(원래 순서), `in_order = (order == list(range(D)))`. 질의 [start, end]는 `hi = bisect_left(starts, end)`, `lo = bisect_right(max_end, start, 0, hi)`로 후보를 정하고, 원래 인덱스 오름차순(`in_order`면 `range(lo, hi)`, 아니면 `sorted(order[lo:hi])`)으로 지금과 같은 `ov = _overlap(...)`; `if ov > 0.0: totals[spk] = totals.get(spk, 0.0) + ov`를 수행한다. `speaker_by_overlap`의 공개 시그니처(list 입력)는 유지하고 내부에서 색인을 받게 한다. D가 작으면(예: D < 16) 기존 전수 경로를 써서 짧은 파일이 느려지지 않게 한다.
- **기대 효과**: quick meeting과 quick suite는 0이다. 60분 model-free align 4.46 s(cProfile, 실제 약 2.3-3.4 s 추정)가 0.1 s 안팎이 되어 전체 74 s의 3-5 %가 준다. 비영어 100분 회의는 15-25 s 추정(미측정)이지만 run 전체의 1-2 %이고 긴 파일을 지배하는 항은 prosody와 STT이므로 S가 아니라 A다. (분석가 원추정: 60분 model-free(노트북, cProfile)에서 align 4.46 s → 약 0.1 s 이하(8,167 × (bisect 2회 + 후보 몇 개))이고, 항이 W·D에서 W·(log D + k)로 바뀐다. quick meeting(MSI)은 DiCoW 경로라 0에 가깝다. 실제 100분 비영어 회의(W≈15,000, D≈3,000이면 `_overlap` 약 4,500만 회)는 측정 필요.; 근거 유형: 로그에서 유도)
- **무손실 근거**: 제외되는 구간은 `max_end ≤ start`(모든 d.end ≤ start)이거나 `d.start ≥ end`이며, 둘 다 비교만으로 `min(end, d.end) - max(start, d.start) ≤ 0`이 되어 원래 코드도 더하지 않는다. 남은 후보는 원래 리스트 순서로 같은 연산을 거치므로 화자별 합의 피연산자와 순서, dict 삽입 순서가 같아 bit-identical이고 `_top_speakers`의 동률 판정 입력도 동일하다.
- **잃을 수 있는 것**: 시간값에 NaN이 있으면 bisect 전제가 깨진다(색인 생성 시 유한성 검사 후 아니면 전수 경로로 보낸다). 한 구간이 파일 전체를 덮으면 후보가 D개로 퇴화하지만 지금보다 bisect 2회만 더 든다. 그 외 없음(순수 Python, 의존성 없음).
- **검증 방법**: tests/test_speed_equivalence.py에 기존 함수를 참조 구현으로 두고 무작위 300건(정렬/비정렬, 겹침, 길이 0, 0.01 격자 동률, 긴 구간)에서 `dict ==`와 `list(items())` 동일, `align_segments` 전체 결과의 dataclass 동일을 확인한다. MSI에서 model-free 60분과 비영어 회의 1건의 align 단계 시간을 잰다.
- **선행 기록**: 없음 (registry 4.16: align은 실험 기록 없음; R138은 interaction의 all-pairs로 별개) (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 사실 진술은 전부 맞다. 제외 논증도 맞다: `pmax <= start`이면 `min(end, d.end) - max(start, d.start) <= 0`, `d.start >= end`도 같아서 원래 코드가 더하지 않는 항만 빠지고, 후보를 원래 인덱스 순으로 돌면 화자별 덧셈 순서가 그대로다. 필요한 guard: (1) diar 시간과 질의 시간이 유한하지 않거나 end <= start이면 기존 전수 경로, (2) 색인은 lazy하게(규칙 1이 실제로 필요한 첫 세그먼트에서, D가 작으면 생략) 만들어 DiCoW 경로와 짧은 파일이 느려지지 않게 한다, (3) 색인은 id(diar) 전역 캐시가 아니라 `align_segments` 안의 지역 객체나 인자로 넘긴다. 가장 강한 반론은 파일 전체를 덮는 긴 구간이 있으면 pmax가 느슨해져 후보가 D로 퇴화하고, 정렬 안 된 diar에서는 `sorted(order[lo:hi])`가 호출마다 더해져 지금보다 느려질 수 있다는 점이다: 이 경우를 equivalence test와 시간 측정에 넣어야 한다. 먼저 MSI에서 model-free 60분과 비영어 긴 회의 1건의 align 시간을 잰다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 없을 것으로 예상(테스트 필요). 독립 추정: quick suite 6개 항목과 quick meeting은 0이다: D가 작거나 DiCoW 경로이고, meeting에서는 speaker_stt.py:437-439가 남기는 others / untouched 세그먼트만 규칙 1을 타서 ms 단위다. 60분 model-free는 cProfile 누적 4.37 s에서 profiler 오버헤드(계측되는 호출이 588만 × 4 = 약 2,350만 회)를 빼면 실제 약 1.8-2.5 s로 추정되고, 색인 후에는 8,167 × (bisect 2회 + 후보 몇 개) = 약 0.02-0.05 s이므로 약 1.8-2.4 s(전체 74 s의 2.5-3 %)가 준다. 비영어 100분 회의는 W 15,000 × D 2,000-3,000 = 3,000만-4,500만 회 × 0.3-0.4 µs = 약 9-18 s로 추정하며(미측정), STT가 오디오 1분당 13.5-42.7 s인 run 전체의 0.2-1.3 %다. 영향도는 S가 아니라 A다. 제외 논증은 다시 유도해도 성립한다: `d.end <= start` 또는 `d.start >= end`만 쓰므로 길이 0이나 뒤집힌 질의, 뒤집힌 diar 구간에서도 원래 코드가 더하지 않는 항만 빠지고, 후보를 원래 인덱스 순으로 돌면 화자별 덧셈 순서와 dict 삽입 순서가 같다. 따라서 1차 검증의 `end <= start` guard는 필요 없고, 꼭 필요한 guard는 diar 시간의 NaN이다: 원래 코드에서 `min(end, nan)`은 end를 돌려주어 NaN 구간이 양의 겹침을 만들지만 정렬과 bisect는 깨지므로, 색인 생성 때 유한성을 검사해 아니면 전수 경로로 보낸다(DiarSegment는 검증 없는 dataclass다). 가장 강한 반론은 이득의 과대 추정이다: `nearest_speaker`(겹침 없는 단어), `_cover_ratio`(짧은 run, 재시작 루프), `_best_match`, `_speech_shares`(단어 없는 세그먼트, Align.__call__에서 한 번 더)의 O(D) 스캔은 그대로 남아, 실제 회의에서는 "0.1 s 이하"가 아니라 수백 ms가 남을 수 있다. 채택된 최적화와 충돌은 없다(R124와 같은 기법이고 torch나 프로세스 전역 상태를 건드리지 않는다). 단, 색인은 `align_segments` 안의 지역 객체로 규칙 1을 처음 타는 세그먼트에서 lazy하게 만들고 D가 작으면 생략해야 DiCoW 경로와 짧은 파일이 느려지지 않는다. ctx.diar_segments는 diarization.py:472, 484에서 (start, end)로 정렬되므로 `in_order` 경로가 정상 경로다. 테스트는 기존 함수를 참조 구현으로 두고 비정렬 diar, 같은 start, 길이 0과 뒤집힌 구간, 파일 전체를 덮는 구간, inf를 포함해 `list(items())` 동일과 `align_segments` 전체 동일을 확인하고, MSI에서 model-free 60분과 비영어 회의 1건의 시간을 잰다.
- **동일 제안(병합됨)**: LXS-01

#### SPK-05 · speaker_stt 교체 단계의 `_diarized` 전방 스캔 O(N·D)를 end 누적 최대 + searchsorted 한 번으로 대체
- **등급**: 영향 B · 정확성 E1 · 공수 XS · 우선순위 P1 · 분류 algorithmic-complexity · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/pipeline/stages/speaker_stt.py:438; src/audioanalizer/pipeline/stages/speaker_stt.py:590-591; src/audioanalizer/pipeline/stages/speaker_stt.py:472-473`
- **현재 동작**: `untouched = [s for s in mine if not _diarized(s, ctx.diar_segments)]`는 영어 1차 세그먼트마다 `any(d.start_sec < seg.end_sec and seg.start_sec < d.end_sec for d in diar)`로 첫 겹침까지 diar를 앞에서부터 훑는다. 시작순 리스트라면 시각 t의 세그먼트는 평균 D/2개, 겹침 없는 세그먼트는 D개를 본다. 100분 회의(N≈2,000, D≈3,000)에서 generator step이 약 3백만 회다.
- **제안**: `__call__`에서 한 번 만든다: `order = np.argsort(d_start, kind="stable")`, `s_sorted = d_start[order]`, `pm = np.maximum.accumulate(d_end[order])`. 세그먼트 전체를 한 번에 `hi = np.searchsorted(s_sorted, seg_end, side="left")`, `touched = (hi > 0) & (pm[np.maximum(hi - 1, 0)] > seg_start)`로 판정한다. `_transcribe`가 이미 만드는 `d_start`/`d_end` float64 배열을 올려서 공유한다.
- **기대 효과**: quick meeting(N 약 100, D 약 150-200)에서는 약 1 ms로 측정 불가 수준이다. 100분 회의에서 N·D/2 약 3백만 generator step x 약 0.1 us = 0.2-0.5 s(정적 추정, 미측정)이고 3시간 파일은 제곱으로 늘어 1-3 s가 된다. speaker_stt는 main thread의 critical path라 wall에 그대로 반영되지만 그 파일의 DiCoW 수 분에 비하면 0.05 % 미만이다. (분석가 원추정: O(N·D)가 O((N + D) log D)로 준다. 100분 회의 0.3-0.5 s, 5분 회의 약 1 ms로 추정한다(측정 필요).; 근거 유형: 정적 추정)
- **무손실 근거**: `∃d: d.start < seg.end ∧ d.end > seg.start`는 `start < seg.end`인 구간들의 end 최대값이 seg.start보다 크다는 것과 동치다. float64 비교만 있고 산술이 없어 불리언이 동일하다.
- **잃을 수 있는 것**: 없음. D = 0이면 hi = 0으로 False가 되어 현행과 같다.
- **검증 방법**: 무작위 400건(비정렬 diar, 접하는 경계 포함)에서 불리언 리스트 동일을 확인한다. 긴 회의에서 437-439행 구간에 타이머를 건다.
- **선행 기록**: R124(창별 near 색인, 채택)와 같은 계열이나 이 스캔은 남아 있다. (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 코드 서술은 맞다: `_diarized`는 438행 한 곳에서만 불리고 `any()`로 첫 겹침까지 선형 주사하며, registry에 이 스캔의 기록은 없다(R124는 창별 near 색인이다). 동치 논증(start < seg.end인 구간의 end 최대값 > seg.start)도 맞고 float64 비교뿐이라 산술이 없다. 다만 '위험 없음'은 틀렸다: (1) D = 0이면 `pm`이 빈 배열이라 `pm[np.maximum(hi - 1, 0)]`가 IndexError를 낸다(`min_speakers`가 0인 설정에서 도달 가능). (2) d.end에 NaN이 있으면 `np.maximum.accumulate`가 NaN을 뒤로 전파해 이후 판정이 모두 False가 되고, seg.end가 NaN이면 searchsorted가 D를 돌려 현행 False가 True로 바뀔 수 있다. guard: D == 0이면 전부 False, 입력이 유한하지 않으면 현행 `_diarized`로 fallback한다. 동치 테스트는 비정렬 diar, 접하는 경계(start == end, 길이 0 구간), 중복 구간, D = 0, N = 1을 넣은 무작위 400건에서 불리언 리스트 동일로 한다. diar가 시작순이라는 전제는 확인 불가이나 제안이 argsort하므로 정확성과 무관하다. `d_start`/`d_end`를 `__call__`로 올려도 테스트는 `_transcribe`를 직접 부르지 않아 깨지지 않는다. 먼저 긴 회의에서 438행에 타이머를 걸어 0.05 s를 넘는지 본다.

#### SPK-06 · `nearest_speaker`의 전수 `_gap` 스캔을 색인 후보(±max_gap) 안의 같은 루프로 축소
- **등급**: 영향 B · 정확성 E1 · 공수 XS · 우선순위 P1 · 분류 algorithmic-complexity · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/pipeline/stages/align.py:155-165 (호출 201, 243, 338)`
- **현재 동작**: 겹침이 없는 단어(diarization 틈의 단어)마다, 그리고 규칙 4에서, D개 전부에 `_gap`을 계산해 최소를 고른 뒤 `best_gap <= max_gap`(0.5 s)일 때만 쓴다. 호출당 O(D)이고 전체는 (겹침 없는 단어 수) × D다.
- **제안**: 유한 `max_gap`이면 SPK-01 색인에서 `hi = bisect_right(starts, end + max_gap + 1e-6)`, `lo = bisect_left(max_end, start - max_gap - 1e-6, 0, hi)`로 후보를 좁힌다. 후보를 원래 인덱스 순으로 같은 루프(`g < best_gap` strict)에 돌린 뒤 같은 `best_gap <= max_gap` 판정을 한다. `max_gap = inf`(243행)는 전수 경로를 유지한다.
- **기대 효과**: quick suite는 0이다. 100분 비영어 회의에서 겹침 없는 단어 450개 × D 3,000 × 약 0.25 µs = 0.3 s 안팎(가정 기반, 미측정)이다. 합성 60분 프로파일에서는 `nearest_speaker`가 상위 목록에 없어(0.08 s 미만) B의 아래쪽이다. (분석가 원추정: 호출당 O(D)가 O(log D + k)로 준다. 100분 회의에서 겹침 없는 단어가 3 %(450개)이고 D가 3,000이면 `_gap` 135만 회가 사라져 0.2-0.4 s로 추정한다(측정 필요).; 근거 유형: 정적 추정)
- **무손실 근거**: 후보 밖 구간은 여유 1e-6(부동소수 오차 약 1e-11보다 훨씬 크다) 때문에 gap > max_gap이 보장된다. 원래 결과가 None이 아니면 전역 최소 gap을 내는 구간이 모두 후보 안에 순서를 유지한 채 있어 strict `<`가 같은 첫 최소를 고르고, 전역 최소가 max_gap보다 크면 양쪽 다 None이다.
- **잃을 수 있는 것**: 없음 (NaN 전제는 SPK-01과 같다).
- **검증 방법**: 무작위와 경계값(gap이 정확히 0.5가 되는 격자, 동률 구간 여러 개) 테스트에서 반환값 동일을 확인한다.
- **선행 기록**: 없음 (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 코드 진술은 맞고 SPK-01의 색인에 의존한다. 논증도 맞다: 후보 밖 구간은 gap > max_gap이고, 원래 결과가 None이 아니면 최소 gap 구간 전부가 후보 안에 원래 순서로 있어 strict `<`가 같은 첫 최소를 고른다. 빠진 guard가 둘 있다: (1) 단어 시간이 NaN이면 `_gap`의 비교가 모두 거짓이라 0.0을 돌려주고 원래 코드는 diar[0]을 고르므로, 질의가 유한하지 않으면 전수 경로로 보내야 한다; (2) end < start인 뒤집힌 단어는 왼쪽 제외 조건(`모든 d.end < start - max_gap`)이 성립해도 `a1 < b0` 분기에서 작은 gap이 나올 수 있으므로 end < start도 전수 경로로 보낸다. `max_gap = inf`(243행)는 전수 유지가 맞다. 경계값(gap이 정확히 0.5, 동률 여러 개, 길이 0 단어) 테스트가 필요하다.

#### SPK-04 · align 규칙 2의 `_cover_ratio`: 호출마다 화자 구간 추출 O(D) + `union_spans` 재정렬을 화자별 병합 구간 캐시 + bisect로 대체하고 재시작 루프의 재계산을 memo로 제거
- **등급**: 영향 B · 정확성 E1 · 공수 S · 우선순위 P1 · 분류 algorithmic-complexity · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/align.py:183-188, 104-106, 260-293; src/audioanalizer/pipeline/base.py:237-245`
- **현재 동작**: 짧은 run(단어 2개 미만 또는 span 0.5 s 미만)마다 이웃 화자별로 `_cover_ratio`가 `[(d.start_sec, d.end_sec) for d in diar if d.speaker_id == speaker_id]`를 만들고, `union_spans`로 그 화자 구간 전부를 다시 정렬·병합한 뒤 병합 구간 전부에 `_overlap`을 계산한다(호출당 O(D + D_s log D_s)). `_absorb_short_runs`는 run 하나를 흡수할 때마다 `break` 후 `_runs(words)`부터 다시 돌아, 변하지 않은 앞쪽 run의 값을 흡수 횟수만큼 다시 계산한다. 합성 프로필에서는 드물었으나 backchannel이 많은 실제 회의의 1차 전사에서는 짧은 run 수 × D 항이 된다.
- **제안**: SPK-01의 색인에 화자별 `raw[spk]`(원래 순서의 (start, end)), `merged[spk] = union_spans(raw[spk])`, `m_starts`, `m_ends`를 한 번 만든다. `end > start`이면 `lo = bisect_right(m_ends, start)`, `hi = bisect_left(m_starts, end)`로 `sum(_overlap(start, end, s, e) for s, e in merged[spk][lo:hi]) / (end - start)`를 계산한다. 순간 구간(end <= start)은 `raw[spk]`에 지금의 `any(s <= start <= e ...)`를 그대로 쓴다(`union_spans`가 길이 0 구간을 버리므로 merged로 대체하지 않는다). `_absorb_short_runs` 안에는 `(start, end, spk) → ratio` dict를 두어 재계산을 없앤다.
- **기대 효과**: quick suite는 0이다. 호출당 약 0.4 ms(D 3,000: 목록 생성 0.18 ms + 정렬·병합 + 합)는 타당하지만 호출 수가 미측정이다: `_cover_ratio`는 run이 2개 이상인 세그먼트의 짧은 run에서만 불리고 재시작은 세그먼트(단어 수십 개) 안에서만 일어나 배수가 작다. 100분 비영어 회의에서 0.3-1.5 s로 추정하며, 합성 프로파일에서는 상위 목록에 없다. (분석가 원추정: 호출당 O(D + D_s log D_s)가 O(log D_s + 겹치는 구간 수)로 준다. 절대값은 측정 필요: D=3,000에서 호출당 0.3-0.5 ms, 짧은 run 1,500개 × 이웃 2 × 재시작 배수면 100분 회의에서 1-3 s 규모로 추정한다.; 근거 유형: 정적 추정)
- **무손실 근거**: `union_spans`는 결정적이므로 캐시한 merged는 호출마다 만들던 리스트와 같다. 병합 구간은 서로 떨어져 정렬되어 있어 `_overlap > 0`인 항은 [lo, hi) 연속 블록이고 제외되는 항은 정확히 0.0이며, 0.0 항은 plain 합(3.11)과 보정 합(3.12+) 모두에서 결과를 바꾸지 않는다. 블록이 비어 int 0이 나와도 나눗셈 뒤 0.0으로 같다.
- **잃을 수 있는 것**: 없음에 가깝다. `_speech_shares`가 쓰는 `_covered_sec`는 질의별로 자른 구간이라 이 캐시 대상이 아니므로 구현 시 섞지 않아야 한다.
- **검증 방법**: 무작위 diar/질의(순간 구간, 길이 0 diar 구간 포함)에서 `_cover_ratio` 신·구 `==`, `_absorb_short_runs` 뒤 단어 화자 동일을 Python 3.11과 3.12 양쪽에서 확인한다. 비DiCoW 회의 1건에서 호출 수와 시간을 센다.
- **선행 기록**: 없음 (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 코드 진술은 맞다: `union_spans`(base.py:237-245)는 e > s인 것만 정렬해 병합하므로 길이 0 구간을 버리고, 병합 결과는 서로 떨어진 정렬 목록이라 겹치는 항은 [lo, hi) 연속 블록이다. 빠지는 항은 `_overlap`이 돌려주는 +0.0뿐이라(`max(0.0, x)`는 -0.0을 내지 않는다) 3.11의 plain 합과 3.12 이상의 보정 합 모두 결과가 같고, 빈 블록의 int 0도 나눗셈 뒤 0.0이다. 순간 구간은 raw span을 그대로 쓰는 것이 맞다. memo는 diar가 고정이므로 순수 함수의 재사용이다. 다만 '1-3 s'는 근거가 약하므로, 채택 전에 비DiCoW 실제 회의 1건에서 `_cover_ratio` 호출 수부터 센다. SPK-01의 색인 위에 얹는 변경이다.

#### SPK-08 · DiCoW load(0.94-1.10 s)를 `_align_untimed` 구간에 투기적으로 겹치기: diar-only 게이트는 확정, 언어 share는 추정
- **등급**: 영향 B · 정확성 E1 · 공수 M · 우선순위 P2 · 분류 model-lifecycle · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/speaker_stt.py:402-429, 448-458; src/audioanalizer/pipeline/runner.py:142, 204-210; src/audioanalizer/_dtypelock.py:20-22; src/audioanalizer/pipeline/stages/stt.py:1150-1202, 555-560`
- **현재 동작**: `SpeakerStt`에는 `preload`나 `prefetch`가 없고(`_LOAD_AT`는 text_metrics뿐이다), DiCoW는 게이트가 모두 통과한 뒤 단계 안에서 load된다(0.94-1.10 s [R131]). 게이트 중 backend, `min_speakers`, `min_changes_per_min`은 diarization만으로 정해지고, share만 1차 전사가 필요하다.
- **제안**: `SpeakerStt.preload(ctx)`를 추가해 STT 단계가 마지막 route 모델을 놓은 직후, `_align_untimed` 직전에 부른다. diar-only 게이트를 그대로 평가하고 그 시점 세그먼트의 share(추정)가 통과하면 `Dicow.load`를 thread에서 시작해 `self._models[key]`에 Future로 둔다. `_load`가 그것을 받고, 최종 게이트가 탈락하면 버린다. main thread의 aligner 호출은 구성 구간 동안 `_dtypelock.LOCK`을 잡거나, dtype 없이 tensor를 만들지 않음을 테스트로 확인한다.
- **기대 효과**: meeting에서 0.2-0.7 s로 본다(load 0.94-1.10 s 중 GIL을 놓는 가중치 read/cast/copy 부분만 겹친다). `_align_untimed` 직전에 시작하면 aligner load 1.38 s와 두 구성이 dtype lock과 GIL을 나눠 써서(R4) 이득이 더 줄 수 있으므로 aligner 구성 직후 시작이 낫다. 게이트 탈락 파일은 0, 추정이 틀린 파일은 load 한 번만큼 손해다. (분석가 원추정: meeting에서 최대 1.1 s다. load의 CPU 부분이 GIL을 나눠 쓰므로 실제로는 0-0.9 s로 본다(R142, R25 사례). 측정 필요.; 근거 유형: 측정 필요)
- **무손실 근거**: 같은 load를 더 일찍 시작할 뿐 모델, 입력, 연산은 같다. 단, 구성 중 process 전역 default dtype이 float16이 되는 문제(_dtypelock.py:20-22)를 막았을 때에 한한다.
- **잃을 수 있는 것**: aligner와 DiCoW 가중치(fp16 약 1.6 GB)가 동시에 올라가므로 peak CUDA를 재야 한다(규칙 4). share 추정이 틀리면 load 한 번을 낭비한다. dtype 경합을 놓치면 출력이 바뀐다. 시간이 옮겨 가기만 할 수 있다.
- **검증 방법**: quick suite A/B에서 meeting wall, peak CUDA, 출력 JSON 동일을 확인한다. 게이트 탈락 파일(mix_de, fleurs)에서 느려지지 않는지 본다. dtype 테스트는 tests/test_dtypelock.py 방식으로 한다.
- **선행 기록**: R142(AST를 DiCoW 옆에: 시간만 이동), R25, R4. 새 각도: GPU가 가벼운 aligner 구간에 DiCoW 자체의 load를 둔다. (검증: 일부 선행)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 가능 · 판정 가드 조건부 유지. 사실 진술은 맞다(`SpeakerStt`에 preload 없음, `_LOAD_AT`는 text_metrics뿐, share 게이트만 1차 전사에 의존하며 `min_language_share`는 0.95다). 필요한 guard: (1) preload가 도는 동안 main thread의 aligner 호출 전체를 `_dtypelock.LOCK` 안에서 실행한다(.venv 안 processor가 dtype 없는 tensor를 만드는지는 확인 불가이므로 테스트로만 믿지 않는다); (2) aligner 뒤의 `_redecode_minority`(stt.py:559-560)가 모델을 올리기 전에 preload를 버리거나 그 경로가 없을 때만 시작해 peak CUDA가 현행을 넘지 않게 한다; (3) cuda에서만 켠다; (4) `SpeakerStt.__call__`의 모든 조기 return과 STT 단계 실패에서 대기 중인 Future를 반드시 해제한다(안 하면 1.6 GB가 tail까지 남는다); (5) load 실패는 `_load`에서 같은 `_LOAD_ERRORS`로 다시 올려 TARGET_SPEAKER_UNAVAILABLE 경로를 유지한다. 가장 강한 반론은 R142와 R37처럼 시간이 옮겨 가기만 한다는 것이므로 `_align_untimed` + speaker_stt 합, peak CUDA/RAM, 출력 JSON 동일을 순서를 바꿔 3회 먼저 잰다.
- **동일 제안(병합됨)**: LGP-05

### 6.9.4 채택 후보 (영향 C: 미세 최적화 · 코드 건강)

#### LGP-14 · DiCoW release의 `empty_cache`는 피크를 낮추지 않는다: 여유가 확인되면 생략한다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 model-lifecycle · 분석가 신뢰도 low · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/speaker_stt.py:430-436`
- **내용**: `finally`에서 `self._models.clear(); gc.collect(); _empty_cuda_cache()`를 한다. 그 뒤에 카드에 올라가는 것은 AST 약 200 MB, Laya, accent ECAPA뿐이다. run 피크는 이미 STT 구간에서 정해졌다. → `gc.collect()`는 유지한다. `torch.cuda.max_memory_reserved() - torch.cuda.memory_reserved()`가 tail 모델 합보다 충분히 크면(예: 1 GiB 이상) `empty_cache`를 건너뛴다. 캐시는 tail 모델이 재사용하거나, 다음 파일의 STT release와 trim이 비운다.
- **효과와 무손실 근거**: release 1회의 empty_cache 몫(0.15 s 이하)과 tail 모델 할당의 cudaMalloc 일부다. 측정 필요다. (측정 필요) / 캐시 반납 시점만 바뀌고 계산은 같다.

#### SPK-09 · `_to_stt_rate(ctx.audio, ctx.sample_rate)`가 stt와 speaker_stt에서 각각 호출된다: 16 kHz float32가 아니면 파일 전체 변환이 두 번
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 low · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/speaker_stt.py:464; src/audioanalizer/pipeline/stages/stt.py:520; src/audioanalizer/pipeline/stages/stt.py:2260-2265`
- **내용**: 두 단계가 같은 인자로 `_to_stt_rate`를 부른다. `sr == 16000`이고 dtype이 float32이면 `np.asarray`가 같은 배열을 돌려줘 비용이 없다. 그렇지 않으면 `resample_poly(...).astype(np.float32)`(또는 float32 전체 복사)를 파일 전체에 두 번 수행한다. ingest가 넘기는 rate와 dtype은 이 unit의 파일에서 확인하지 못했다. → STT 단계가 만든 16 kHz float32 배열을 `(id(ctx.audio), ctx.sample_rate)` 키로 Context의 비직렬화 슬롯에 두고 speaker_stt가 재사용한 뒤 해제한다. 입력이 이미 16 kHz float32이면 지금처럼 아무것도 저장하지 않는다.
- **효과와 무손실 근거**: 조건부다. 조건이 성립하면 파일 전체 `resample_poly` 1회와 임시 배열 T × 16,000 × 4 B가 사라진다. 성립하지 않으면 0이다. 측정 필요(ingest 뒤의 `ctx.sample_rate`와 `ctx.audio.dtype`). (측정 필요) / 같은 함수가 같은 입력으로 만든 동일 배열을 재사용한다.

#### SPK-12 · timestamp 경로의 채점 `_score`가 계산해 CPU로 옮긴 `token_probs`를 곧바로 버린다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:1664-1669; src/audioanalizer/pipeline/stages/stt_models.py:1960-1962; src/audioanalizer/pipeline/stages/stt_models.py:1967-1970`
- **내용**: DiCoW(`timestamped = True`)의 `attempt`는 `_score(...)` 결과를 `replace(score, tokens=..., token_probs=np.zeros(0))`로 덮어쓴다. 그런데 `_score`는 그 전에 [토큰 수, eot] softmax, gather, `.cpu().numpy().astype(np.float64)`를 수행한다. 창당, 그리고 fallback 시도당 1회씩이다. → `_score`에 `probs: bool = True` 인자를 두고 timestamp 경로의 채점 호출(1667행)만 False를 넘겨 1960-1962행을 건너뛰고 `np.zeros(0)`을 돌려준다. 단어 시간 pass(1680행)는 그대로 둔다.
- **효과와 무손실 근거**: 시도당 softmax 1회(약 200 × 5만 원소), kernel 몇 개, device→host 복사 1회가 준다. meeting 32창에서 수 ms다. (정적 추정) / 버려지는 값의 계산만 생략한다. `logp`, `no_speech`와 이후 pass는 같은 입력에 같은 연산을 한다.

#### SPK-13 · `_inside`가 단어마다 foreign 시작 리스트를 새로 만든다 (O(F)/단어)
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 data-structure · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/speaker_stt.py:504; src/audioanalizer/pipeline/stages/speaker_stt.py:594-596; src/audioanalizer/pipeline/stages/speaker_stt.py:467-468`
- **내용**: `_inside(t, spans)`의 `bisect.bisect_right([s for s, _e in spans], t)`가 DiCoW 단어마다 길이 F의 리스트를 만든 뒤 bisect한다. 합계는 W_dicow × F다. → `_transcribe`에서 `foreign_starts = [s for s, _e in foreign]`을 한 번 만들어 `_inside(t, foreign, foreign_starts)`로 넘긴다. `foreign`이 비면 필터 자체를 건너뛴다.
- **효과와 무손실 근거**: meeting(F는 10 이하, 단어 약 900개)에서 1 ms 미만이고, 100분 회의(F≈60, W≈15,000)에서 30-40 ms로 추정한다. (정적 추정) / 같은 리스트 값에 같은 bisect를 한다.

#### SPK-10 · DiCoW 첫 batch의 log-mel은 main thread에서 직렬로 만든다: processor load 직후 worker에 넘겨 가중치 load와 겹치기
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 concurrency · 분석가 신뢰도 low · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/speaker_stt.py:549-556; src/audioanalizer/pipeline/stages/speaker_stt.py:285-298; src/audioanalizer/pipeline/stages/stt_models.py:1703-1738`
- **내용**: `_decode_windows`는 다음 batch의 features만 worker에 맡긴다(`if ahead is not None and nxt`). 첫 batch 8창의 features는 `_features` 안에서 main thread가 만든다. R128에서 3개 batch를 미리 만들어 0.3 s(8.668 → 8.36)를 얻었으므로 batch당 약 0.1 s다. 창 목록(`jobs`)은 diarization과 오디오만으로 정해져 load 전에 만들 수 있다. → `__call__`에서 `jobs` 구성을 `_load` 앞으로 옮긴다. `Dicow.load`를 processor(293행)와 모델(294행) 단계로 나눠, processor가 준비되면 첫 batch clip들을 `_feature_pool()`에 `(x, sr, future)`로 제출하고 load 뒤 `model._ahead`에 넣는다. `_take_ahead`가 샘플 비교로 그대로 가져간다.
- **효과와 무손실 근거**: meeting에서 약 0.1 s(R128에서 유도)다. load와 GIL을 나눠 쓰므로 실측이 필요하다. (로그에서 유도) / 같은 `_cpu_features`를 같은 샘플에 적용한다. 다만 모델 구성 중 default dtype이 float16인 순간에 feature extractor가 dtype 없는 tensor를 만들지 않는다는 점을 테스트로 확인해야 한다(_dtypelock.py:10-11의 경고).

#### SPK-11 · `_best_match`와 `_speech_shares`의 O(D) 스캔도 같은 색인으로 좁히고, `Align.__call__`의 `_speech_shares` 재계산 제거
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 algorithmic-complexity · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/align.py:127-139; src/audioanalizer/pipeline/stages/align.py:168-180; src/audioanalizer/pipeline/stages/align.py:65-69; src/audioanalizer/pipeline/stages/align.py:334-341`
- **내용**: 이웃 없는 동률(`_break_tie` 228, `speaker_by_overlap` 151, 규칙 4의 340)마다 `_best_match`가 D개 전부의 IoU를 계산한다. 단어 없는 세그먼트마다 `_speech_shares`가 D개를 훑는다. `Align.__call__`은 미배정 wordless 세그먼트에 `_wordless_speaker`가 이미 계산한 `_speech_shares`를 다시 계산한다. `word_timestamps: false`나 aligner 실패가 많은 파일에서는 N·D가 된다. → `_speech_shares`는 SPK-01 후보(원래 순서)에만 같은 `e > s` 판정을 적용한다. `_best_match`는 후보에만 같은 루프(`iou > best_iou`, 초기값 -1.0)를 돌리고, 끝난 뒤 `best_iou <= 0.0`이면 색인의 `first_pos[spk]`(화자의 첫 원래 인덱스)가 가장 작은 candidate를 돌려준다(diar에 없으면 `candidates[0]`). `align_segments`가 shares가 있는데 None이 된 세그먼트를 표시해 `__call__`이 재계산 없이 센다.
- **효과와 무손실 근거**: 호출당 O(D)가 O(log D + k)로 준다. 호출 빈도가 낮아 보통 수 ms이고, wordless 세그먼트가 많은 설정에서만 의미가 있다(측정 필요). (정적 추정) / 겹치지 않는 구간의 IoU는 정확히 0.0이라, 양수 IoU가 하나라도 있으면 결과는 후보 안의 첫 최대다. 하나도 없으면 원래 코드는 리스트에서 처음 만난 candidate 화자 구간(0.0 > -1.0)을 고르며 이를 `first_pos`로 재현한다. `_speech_shares`의 by_spk 삽입 순서와 `union_spans` 입력은 동일하다.

#### SPK-14 · speaker_stt 미세 정리: `canonical_lang` 4회 통과, `word_key` 중복, `join_letters`의 O(L³), `_window`의 전 span 스캔, 죽은 `_models` 캐시
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/speaker_stt.py:414-416; src/audioanalizer/pipeline/stages/speaker_stt.py:437; src/audioanalizer/pipeline/stages/speaker_stt.py:465-468; src/audioanalizer/pipeline/stages/speaker_stt.py:217-223; src/audioanalizer/pipeline/stages/speaker_stt.py:247; src/audioanalizer/pipeline/stages/speaker_stt.py:160-163; src/audioanalizer/pipeline/stages/speaker_stt.py:434`
- **내용**: (a) `langs`와 세그먼트별 `canonical_lang(s.language)`를 `__call__`(415, 437)과 `_transcribe`(466, 467-468)에서 모두 네 번 계산한다. (b) `word_key`(정규식)를 `join_letters`의 while(219)과 join(222), `borrow_format`(247)에서 단어당 2-3회 부른다. (c) 매칭 없는 한 글자 run 길이 L이면 시작 i마다 run 끝을 다시 찾고 `range(j, i + 1, -1)`의 각 end에서 key를 다시 이어 붙여 최악 O(L³)이다. (d) `_window`가 창마다 화자의 span 전부를 훑는다(M_s × D_s). (e) `self._models`는 실행마다 `clear()`되어 캐시 역할을 하지 않는다. → (a) `__call__`에서 `mine`/`others`를 한 번 분할해 `_transcribe`에 넘긴다. (b)(c) 창마다 `keys = [word_key(w.text) for w in words]`를 한 번 만들고, run 끝과 누적 연결 문자열을 i마다 한 번 계산한다. (d) 시작 정렬된 spans에서 창 [a, b]와 만나는 범위만 본다(뒤따르는 `union_spans`가 정렬하므로 순서 무관). (e)는 그대로 두거나 단일 속성으로 단순화한다.
- **효과와 무손실 근거**: 100분 회의에서 합쳐 수십 ms, meeting에서 수 ms다(단어당 약 1-2 µs × W, 세그먼트당 약 1 µs × 4N). (정적 추정) / 같은 순수 함수의 같은 값을 재사용한다. (d)는 `union_spans`에 들어가는 원소 집합이 같다.

#### SPK-15 · align 미세 정리: `_break_tie`의 slice 복사, 단일 화자 `_top_speakers` 지름길, `_absorb_short_runs`의 처음부터 재시작
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 data-structure · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/align.py:218-228; src/audioanalizer/pipeline/stages/align.py:119-124; src/audioanalizer/pipeline/stages/align.py:203-205; src/audioanalizer/pipeline/stages/align.py:260-274`
- **내용**: (a) `_break_tie`가 동률마다 `reversed(words[:i])`와 `words[i + 1 :]`로 단어 리스트를 복사한다(동률 수 × 세그먼트 단어 수). (b) 대부분의 단어는 한 화자만 겹치는데도 `_top_speakers`가 `max`, generator, `sorted`를 수행한다. (c) `_absorb_short_runs`는 흡수 뒤 run 0부터 다시 평가하며 `_runs(words)`를 매번 다시 만든다. → (a) `for j in range(i - 1, -1, -1)`과 `range(i + 1, len(words))` 인덱스 루프로 바꾼다. (b) `_assign_words`에서 `len(totals) == 1`이면 `w.speaker_id = next(iter(totals))`로 둔다. (c) run k를 흡수한 뒤 새 run 리스트의 `max(0, k - 1)`부터 재개한다.
- **효과와 무손실 근거**: 단어당 약 0.5 µs와 동률당 slice 비용이 준다. 60분 비DiCoW 파일에서 수 ms-수십 ms다. (정적 추정) / (a) 같은 순서로 같은 원소를 본다. (b) 원소 하나면 `top - v = 0 < tol`(tol ≥ 1e-9)이라 원래도 그 화자 하나를 돌려준다(겹침 초는 유한). (c) run 0..k-2는 자신과 이웃의 화자가 바뀌지 않아 다시 평가해도 None이고, 달라질 수 있는 첫 run은 k-1이다.

### 6.9.5 조건부 후보 (E3: 출력이 바뀔 수 있어 A/B 규칙으로 동등 이상이 증명될 때만)

#### SPK-02 · [E3, A/B 필수] DiCoW 인코더 입력을 batch의 가장 긴 창 길이로 절단 (지금은 모든 창을 30 s로 패딩해 1500프레임 전부 인코딩)
- **등급**: 영향 A · 정확성 E3 · 공수 M · 우선순위 X · 분류 gpu-inference · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/speaker_stt.py:326-359, 547; src/audioanalizer/pipeline/stages/stt_models.py:1703-1718, 1389, 1397, 1649`
- **현재 동작**: `_cpu_features`가 Whisper feature extractor의 기본 패딩으로 창마다 [128, 3000]을 만들고, `_encode_many`는 창 길이와 무관하게 1500프레임 × 32층을 돈다. meeting 32창에서 인코더가 4 batch 7.02 s 중 5.08-5.20 s다 [R131]. 창은 길이 내림차순으로 묶이므로(547행) 뒤쪽 batch에는 짧은 창만 모인다. 350행 `embed_positions.weight[: x.shape[1]]`와 358행 `self._mask[:, : x.shape[1]]`는 이미 짧은 입력을 받아들이는 형태다.
- **제안**: batch마다 `T_b = min(1500, 가장 긴 창 초 × 50의 짝수 올림)`을 구해 `feats[:, :, : 2*T_b]`만 conv에 넣고 마스크는 `[:, :T_b]`를 쓴다. decoder cross-attention과 `_score`의 `weights[..., : n_frames // 2]`는 그대로 동작한다. 설정 키(예: `stt.target_speaker.trim_encoder`, 기본 off)로만 넣고 A/B 통과 전에는 켜지 않는다.
- **기대 효과**: 인코더 5.1 s(4 batch × 약 1.28 s)에서 길이 내림차순 batch의 T가 1.0 / 0.45 / 0.22 / 0.1 정도라면 선형 비용만으로 1.5-2.8 s가 줄 수 있다(창 길이 분포 미측정). 단, graph decode의 key에 인코더 길이가 들어 있어(stt_models.py:1389) batch마다 새 static cache와 capture가 생기므로 그 비용을 빼야 한다. (분석가 원추정: 인코더 비용은 대략 프레임 수에 비례하고 attention은 제곱에 비례한다. 창 길이 분포를 모르므로 측정 필요(`jobs`의 b-a 히스토그램). AMI bench 평균 18.5 s [R132] 수준이면 인코더 5.1 s 중 1.5-2.5 s로 추정한다.; 근거 유형: 측정 필요)
- **무손실 근거**: 모델 입력이 달라진다(30 s 패딩의 무음 프레임이 self/cross-attention에서 빠진다). 텍스트, 단어 시간, avg_logprob이 모두 변할 수 있고, 30 s 문맥으로 학습된 Whisper 계열은 정확도가 떨어질 가능성이 높다.
- **잃을 수 있는 것**: cpWER/WER 악화 가능성이 크다(규칙 1, 2). batch마다 입력 길이가 달라져 conv/CUDA graph가 새 shape를 만나 느려질 수 있다(R57 유형). A/B 통과 전에는 채택할 수 없다.
- **검증 방법**: dicow_bench(EN2002a 71창)에서 texts/WER/시간/peak CUDA를 보고, quick meeting과 AMI 4 + ICSI 4 회의에서 cpWER/WER/DER A/B를 한다. 하나라도 나빠지면 기각한다.
- **선행 기록**: R131(열린 과제: 인코더 5.1-5.2 s), R57, 열린 과제 10. 패딩 프레임 절단 자체는 registry에 시도 기록이 없다. (검증: 일부 선행)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 가능 · 판정 조건부(E3). 코드 진술은 맞다(350행과 358행의 slicing, 3000프레임 패딩, 길이 내림차순). 그러나 E3이고 통과 가능성이 낮다: 30 s 패딩으로 학습된 Whisper/DiCoW는 패딩 프레임이 attention에서 빠지면 모든 프레임의 출력이 바뀌어 텍스트, 단어 시간, avg_logprob이 달라진다. finding이 놓친 손실이 둘 있다. (1) T_b를 batch의 최장 창으로 정하면 한 창의 결과가 batch 구성에 의존하게 되어, OutOfMemoryError로 batch가 반으로 갈릴 때(speaker_stt.py:572-579) 같은 파일의 출력이 달라진다(결정성 손실): 창 자신의 길이로 정한 고정 bucket끼리만 묶어야 한다. (2) `_WhisperGraph`의 key가 (rows, 인코더 길이, group)이고 MAX_STEPS = 3이라 길이가 바뀔 때마다 capture가 새로 생겨 시간과 CUDA 메모리가 든다(R71, R57 유형). 기본 off 설정 키로만 넣고, dicow_bench 71창과 AMI 4 + ICSI 4 A/B에서 cpWER/WER/시간/peak CUDA가 모두 통과할 때만 채택한다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 조건부(E3) · 손실 가능. 독립 추정: 인코더는 4 batch × 약 1.28 s = 5.1 s다. 층 연산량은 T에 선형인 부분(projection + FFN, 12·T·d²)이 약 84 %, T²인 attention이 약 16 %(T 1500, d 1280)이므로 batch 비용은 약 1.28 × (0.84r + 0.16r²)다(r = T_b / 1500). batch별 최장 창이 30 / 25 / 17 / 9 s이면 1.28 + 1.04 + 0.68 + 0.34 = 3.34 s로 약 1.8 s가 줄고, 창 대부분이 30 s에 가까우면(5분 × 화자 4명에 32창이라 그럴 수 있다) 30 / 30 / 25 / 15 s에서 4.19 s로 약 0.9 s가 준다. 여기서 batch마다 새로 생기는 graph capture 비용을 빼야 한다: 키에 인코더 길이가 들어 있어 지금 2개인 키가 최대 8개가 되고 MAX_STEPS 3이라 교체가 생긴다. 순이득은 0-1.5 s 범위이고 음수일 수도 있다(창 길이 분포와 capture 시간 모두 미측정). 출력 변화는 확실하다(텍스트, 단어 시간, avg_logprob, no_speech_prob). 가장 강한 반론은 `Whisper.transcribe_many`의 불변식(stt_models.py:1618-1621, "A clip's result does not depend on the others")이 깨진다는 점이다: T_b를 batch의 최장 창으로 정하면 한 창의 결과가 `batch_windows` 값, 다른 화자의 diarization, OutOfMemoryError 분할(speaker_stt.py:572-579)에 따라 달라져 GPU 메모리 상태에 따른 비결정성이 생긴다(규칙 5). 이를 피하려면 창 자신의 길이로 정한 고정 bucket을 써야 하는데 그러면 이득이 더 준다. 정확도 위험도 크다: Whisper와 DiCoW는 30 s 패딩으로 학습되었고, DiCoW는 timestamp token에 의존하는데(R129) batch의 최장 창은 뒤쪽 무음이 전부 사라진다. 끝 timestamp와 EOT가 흔들리면 fallback 시도가 늘어 일부 창은 오히려 느려진다(규칙 3). `_WhisperGraph`의 키(stt_models.py:1389)에 인코더 길이가 있고 MAX_STEPS = 3(1364, 교체 1397)이라 batch마다 capture가 새로 생긴다. 이는 기각된 R71과 같은 유형이고, MAX_STEPS를 올리면 CUDA가 늘며(graph 약 +400 MB, R127) R99의 위험이 따른다. 구현은 가능하다: port가 `enc.forward`를 거치지 않고 conv1 / conv2를 직접 부르며 features-ahead, FDDT 마스크, `_score`의 slicing과 충돌하지 않는다. transformers의 `WhisperEncoder.forward`가 3000프레임이 아닌 입력을 거부한다는 것은 기억에 의한 것이므로 설치본의 modeling_whisper.py에서 확인해야 한다. 코드를 쓰기 전에 quick meeting의 `jobs` 창 길이 히스토그램을 먼저 본다: 대부분 25 s 이상이면 여기서 접는다. 진행한다면 기본 off 키로만 넣고 dicow_bench 71창과 AMI 4 + ICSI 4의 A/B(cpWER / WER / DER / 시간 / peak CUDA)를 모두 통과해야 하며, 통과 가능성은 낮다.

#### SPK-07 · [E3, A/B 필수] DiCoW 창별 teacher-forced pass 2회(채점, 단어 시간)를 batch 단위로 묶기
- **등급**: 영향 B · 정확성 E3 · 공수 M · 우선순위 X · 분류 batching · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:1627-1637; src/audioanalizer/pipeline/stages/stt_models.py:1664-1669; src/audioanalizer/pipeline/stages/stt_models.py:1678-1680; src/audioanalizer/pipeline/stages/stt_models.py:1932-1970; src/audioanalizer/pipeline/stages/stt_models.py:1990-1995 (hook의 `w[0, hs]`); src/audioanalizer/pipeline/stages/speaker_stt.py:311-324`
- **현재 동작**: `transcribe_many`는 인코더와 첫 greedy decode만 batch로 돌리고, 그 뒤 `_finish`를 창별로 부른다. 창마다 `_score(..., attention=False)`(timestamp 포함 시퀀스, 1667행)와 `_score(..., attention=True)`(eager, 1680행)를 각각 단일 행으로 실행하며, 호출마다 `torch.tensor([ids])` 생성과 host sync 3-4회(`float(logp.mean())`, `float(no_speech)`, `.cpu()`)가 따른다. meeting 32창이면 forward 64회다.
- **제안**: `transcribe_many`에서 `firsts`가 나온 직후 B개 행의 ids를 eot로 오른쪽 패딩해 채점 forward 1회로 돌리고, 행별 slice에서 logp와 no_speech를 읽는다. 통과한 행들의 단어 시간 pass도 eager batch 1회로 돌려 hook이 `w[b, hs]`를 행별로 보관하게 한다. 실패한 행만 지금의 창별 fallback 경로로 보낸다. decoder self-attention이 causal이므로 오른쪽 패딩은 수학적으로 앞 위치에 영향을 주지 않는다.
- **기대 효과**: quick meeting 0.1-0.4 s로 본다(미측정). 4 batch 7.02 s에서 인코더 5.08-5.20 s를 뺀 1.82-1.94 s 안에 greedy generate 4회, DTW와 median 32회(large-v3에서 21.6 ms/회, 약 0.5 s), feature와 mask가 함께 있어 `_score` 64회 몫은 0.3-0.6 s를 넘기 어렵고 batch화가 그 60-70 %를 줄인다. 상한 0.8 s는 이 예산과 맞지 않는다. 긴 회의에서는 창당 6-12 ms씩 줄어 100분에 수 초가 된다. (분석가 원추정: forward 64회가 8회로 준다. 4 batch 7.02 s에서 인코더를 뺀 약 1.8-1.9 s가 상한이고(generate, pass 64회, DTW 32회의 분해는 로그에 없다), 0.3-0.8 s로 추정한다. 측정 필요(DiCoW 경로의 `_score` 타이머).; 근거 유형: 측정 필요)
- **무손실 근거**: fp16 batch kernel은 단일 행과 다르게 반올림한다(R125의 class (c) 서술). avg_logprob이 `WHISPER_MIN_LOGPROB` 경계에서 뒤집히거나 DTW 경로가 달라져 단어 시간이 변할 수 있다. DiCoW 경로는 이미 base와 bit-exact가 아니어서 A/B 규칙이 기준이다.
- **잃을 수 있는 것**: eager cross-attention weight [B, 20, L, 1500]의 일시 메모리(B=8, L=448이면 층당 약 215 MB)가 peak CUDA를 올릴 수 있다(DiCoW 구간은 약 2.9 GB로 여유는 있다). 단어 시간과 fallback 결정이 변할 수 있다.
- **검증 방법**: dicow_bench 71창에서 texts와 words+times 일치 수, WER, peak alloc을 보고, quick meeting과 AMI/ICSI에서 cpWER/WER/DER A/B를 한다. CPU fp32에서는 행별 결과가 `allclose(1e-6)`인지 테스트한다.
- **선행 기록**: R125(채점과 단어 시간은 clip별로 두는 설계, 묶는 실험 기록 없음), R87(router Whisper의 batch화는 bit-exact 기준으로 기각): DiCoW는 class (c)로 받아들여진 경로라 기각 사유가 그대로 적용되지 않는다. R131. (검증: 일부 선행)
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 가능 · 판정 조건부(E3). 코드 서술은 확인했다: `Dicow.timestamped = True`(speaker_stt.py:274)라 창마다 `_score(attention=False)` 뒤 `_score(attention=True)`가 단일 행으로 돌고, sampling은 호출마다 같은 seed라 채점 순서를 바꿔도 난수 순서는 변하지 않는다. 다만 64회는 모든 창이 temperature 0에서 통과하고 무음이 아닐 때의 값이다. 메모리 위험은 과소 서술됐다: 더 큰 일시 텐서는 cross-attention이 아니라 logits [B, L, 51866]이며, 지금처럼 `.float()`, `log_softmax`, text `softmax`를 batch 전체에 하면 B=8, L=448에서 fp32 743 MB가 3벌(약 2.2 GB)이라 6 GB 카드에서 shared memory로 넘칠 수 있다. eager weight도 softmax 전후 2벌이라 층당 약 430 MB까지 간다. guard: forward만 batch로 하고 후처리는 행별 slice로 하며, 행 수 x L에 상한을 두고 넘으면 창별 경로로 보낸다. batch 채점의 OOM은 `_decode_batch`의 반분으로 가서 인코더를 다시 돌리므로 그 batch는 지금보다 느려진다. 출력 변화는 GPU fp16에서 확실하다: `avg_logprob`, `no_speech_prob`(speaker_stt.py:511)와 단어 `confidence`(500행)가 1e-6을 넘게 달라지고, `WHISPER_MIN_LOGPROB` -1.0 경계에서 fallback 결정이, DTW에서 단어 시간이 바뀔 수 있다. 그래서 A/B 규칙(dicow_bench 71창의 texts, words+times, WER, peak alloc, 그리고 quick meeting과 AMI/ICSI의 cpWER/WER/DER, peak CUDA)으로만 채택할 수 있다. R131과 open lead 10이 '창당 teacher-forced pass 2회'를 미해결로 적었고 R125는 이를 clip별로 둔 설계이며, R87의 bit-exact 기각 사유는 class (c)인 DiCoW에 그대로 적용되지 않는다. 먼저 DiCoW 경로의 `_score` 합계 시간을 타이머로 재서 0.3 s에 못 미치면 버린다.

### 6.9.6 기각 · 중복

- **SPK-03 · [E3, 기본 불허] DiCoW가 교체할 영어 세그먼트의 forced alignment 생략: 1차 단어 시간은 `borrow_format`의 ±1 s 최근접 선택에만 쓰인다** (`src/audioanalizer/pipeline/stages/speaker_stt.py:414-421, 437-439, 466-471, 175-234, 504-508; src/audioanalizer/pipeline/stages/stt.py:555-560, 1177-1196`): 실험안: `_run_routes` 뒤 diar-only 게이트와 text.split() 기반 share가 통과하면 교체 대상 세그먼트의 정렬을 건너뛰고, 단어 시간을 세그먼트(또는 chunk의 VAD 조각) 안에서 글자 수 비례로 배분해 `_first_index`에만 쓴다. DiCoW load 실패나 최종 게이트 탈락 시에는 그때 정렬을 수행한다. `untouched`와 타 언어 세그먼트는 지금처럼 정렬한다. **기각 사유**: 손실 확실. '살아남는 것은 단어 수와 `_first_index`의 text, start_sec뿐'이라는 진술이 틀렸다. (1) `untouched`(speaker_stt.py:438)는 `split_timed_segment`로 나뉜 조각마다 `_diarized`를 물어 정하므로, 정렬을 건너뛰면 diarization 틈에 있던 문장 조각이 chunk 통째 세그먼트에 묻혀 최종 전사에서 사라진다(단어 손실). (2) `_align_untimed` 뒤의 `_check_labels`와 `_redecode_minority`(stt.py:557-560)가 나뉜 세그먼트 단위로 언어 label을 정하고, 그 label이 `mine`/`others`/`foreign`을 갈라 DiCoW 단어의 삭제(504행)까지 바꾼다. (3) 1차 단어 시작 시간은 `borrow_format`뿐 아니라 `join_letters`("g c c" -> "GCC")에도 쓰여 WER에 보이는 단어 자체가 바뀐다. 대소문자와 구두점 변화는 WER 정규화로는 보이지 않아 A/B 규칙으로 '같거나 낫다'를 증명할 수도 없으므로, guard로 없앨 수 없는 규칙 1 위반이다.

- LXS-01 · align의 화자 배정이 단어마다 diar 세그먼트 전체를 선형 주사한다(O(W·D)): 정렬 인덱스로 후보만 주사 → **SPK-01**에 병합(같은 변경).
- LGP-05 · DiCoW를 aligner의 alignment loop 동안 thread에서 미리 올린다 → **SPK-08**에 병합(같은 변경).

## 6.10 운율 (prosody) · 음성 품질 (voice_quality)

### 6.10.1 알고리즘 분석

**[VQP] 음성 품질 · 운율 · 자식 프로세스**

**VQP: voice quality, prosody 단계, child 프로토콜**

**임계 경로에서의 위치.** GPU 실행에서 prosody는 60 s 이상이면 STT 시작에 뜨는 child 프로세스에서 돈다(quick meeting 1.69 s). STT(53 s) 옆에 완전히 숨으므로 이 단위의 속도 개선은 quick suite wall을 거의 바꾸지 않는다. 이득이 나는 곳은 (1) peak RAM, (2) model-free, CPU-only, 60 s 미만 inline 실행, (3) 긴 파일에서 child의 CPU와 수명이다. laptop profile(60분, model-free, 합성음, 프로파일러 포함, 지시적)에서는 prosody가 47.9 s로 run 74.0 s의 65 %다.

**`analyze_voice` (화자당 1회).** 화자의 piece를 30 s 이하 block으로 잘라 block마다 세 가지를 한다. 시간은 O(T_spk·sr)이고 모든 항이 선형이다(20분 대 60분 비 3.0).
- `_periodicity`: 10 ms frame(16 kHz, f0_min 60에서 폭 543 sample)마다 FFT(nfft 576) 정규화 교차상관, local max 2회, sinc 보간 2회. O(F·nfft·log nfft). 메모리는 block의 frame 수 × 543 × 8 B짜리 임시가 약 10벌이다. 60분 누적 10.0 s.
- `_collect_periods` → `_run_marks` → `_walk`: 유성 run마다 가운데에서 좌우로 주기 mark를 하나씩 찾는다. step당 `np.correlate` 1회, numpy 호출 약 15회, Python 산술이 든다. O(주기 수)이나 mark가 앞 mark에 의존하고 분자가 lag별 BLAS dot이어서 bit 동일 벡터화는 불가능하다. 60분에 440,593 step, 누적 14.4 s(self 6.3 s).
- `add_chain` / `_cycle_peaks`: chain(평균 약 27 mark)마다 작은 배열에 numpy 호출 수십 회가 돈다. 비용은 거의 전부 호출 오버헤드다. 16,493회, 누적 10.0 s. block 단위 일괄 처리로 bit 동일을 지킬 수 있다(VQP-04).
- `_formants`: 11 kHz resample(321 tap FIR를 호출마다 재설계) → pre-emphasis → 50 ms Gaussian 창 → Burg(차수 10, 256행 묶음, 단계당 7 pass) → 10×10 companion `eigvals`. O(F_v·(10·7·550 + 10³)). 누적 14.4 s(Burg 6.1 s, eigvals 2.85 s). Burg 분모 점화식, 다른 근 찾기, FFT 크기나 dtype 변경은 E2/E3이고 대역폭 400 Hz, 90 Hz 임계 판정을 뒤집을 수 있어 제외했다.

**`Prosody.__call__`.** 전체 파일 float64 배열 x, x_lvl, x_f0(각 8·T·sr B)를 동시에 쥔 채 rms, f0, intensity track을 만든다(O(T·sr)). 화자마다 전체 frame 길이(T/hop) pass가 약 25회 돈다: O(S·T/hop). `overlap_spans()`는 캐시 없이 S+1번 계산된다(O((S+1)·D log D)). 출력 list는 frame마다 Python `round`를 부르고(60분 약 70만 회), timeline은 bin마다 numpy를 부른다. voice quality는 화자별 thread pool(`cpu_threads()`, 최대 4)에서 돌지만 walk가 GIL을 잡는다.

**child 프로토콜.** 부모는 header pickle(O(D))과 float32 오디오 raw bytes(4·T·sr B)를 pipe로 보낸다. child는 인터프리터 시작 → `audioanalizer/__init__`(pkgmap, tfimport hook, pydantic schema) → header unpickle 때 `pipeline/__init__` → runner → stage 모듈 14개 전부 import → prosody 실행 → 답 pickle(O(T/hop + S·bin)) 순서로 간다. 답은 4 KB pipe에 막혀 부모가 prosody 자리에서 읽을 때까지 child가 살아 있다(VQP-02). `child_worth`는 길이와 diarization 유무만 보므로 겹칠 작업이 없는 model-free에서도 child를 띄운다(VQP-01). 60 s 임계 자체는 유지가 맞다. 그 아래에서는 측정이 0.34 s/분 수준이라 RAM +108 MB를 정당화하지 못한다.

**초선형 항.** 이 단위에는 없다. 이중선형 O(S·T/hop)과 O(S·D log D)만 화자가 많은 긴 회의에서 보인다.

**profile 주의.** `analyze_voice` 누적 23.5 s는 하위 함수 합(약 42 s)보다 작다. 스레드 프로파일 병합의 결과로 보이며, 이 분석은 함수별 수치를 썼다.

### 6.10.2 후보 요약표

| ID | 제목 | 상태 | 영향 | 정확성 | 공수 | 우선순위 | 기대 효과 |
|---|---|---|---|---|---|---|---|
| LCP-02 | `Prosody.child_worth` 가 STT 에 일이 있는지 보지 않는다: stt.backend none (model-free) 실행은 child 시작 비… | 채택 후보 | A | E0 | XS | P0 | 60 s 이상의 STT-none 실행마다 child import 1.75 s(MSI, R34) + Popen + 오디오 pipe 전송(60분 230 MB)이 critical path에서 빠진다. 지시적으로 2분 실행은 2.03 + 1.75 s에서 2… |
| VQP-02 | child의 답이 4 KB pipe에 막혀 child 프로세스가 STT 내내 살아 있다: reader 스레드로 답을 미리 받아 child를 곧바로 종료시킨다 | 채택 후보 | A | E0 | S | P0 | child가 STT 시작 + 약 3.6 s에 끝나므로 그 뒤 약 58 s 동안 import 108 MB + float32 오디오(5분 19 MB, 100분 384 MB)가 빠진다: 5분 약 130 MB, 100분 약 0.5 GB다. 다만 R34의 t… |
| VQP-03 | 전체 파일 float64 배열 3개(x, x_lvl, x_f0)가 f0_track 동안 동시에 살아 있다: 호출 순서를 바꾸고 일찍 놓는다 | 채택 후보 | A | E0 | S | P0 | hum이 있으면 stage peak가 24N에서 16N으로 8N 바이트 준다(5분 38 MB, 60분 461 MB, 100분 768 MB: 산술이 맞고 TARGET_SR = 16000이다). hum이 없는 보통 파일은 dc_block과 intensi… |
| VQP-09 | _periodicity가 30 s block의 frame 전부를 한 번에 FFT한다: 행 묶음(예: 256)으로 나눠 임시 메모리와 캐시 부담을 줄인다 | 채택 후보 | B | E1 | S | P1 | 16 kHz 30 s block에서 스레드당 동시 임시는 약 107 MB다(frames 13 + seg 13 + spec / ref 각 13.9 + irfft 13.8 + seg*seg / cumsum / sq 각 13 + den 계열). 제안대로면… |
| VQP-04 | add_chain / _cycle_peaks를 chain마다가 아니라 block마다 한 번에 처리한다(chain별 합의 순서는 유지) | 채택 후보 | B | E1 | M | P2 | profile의 10.0 s는 cProfile 과대(1.3-2배)와 완전 유성 합성음을 포함하고, chain별로 남겨야 하는 _sinc_peak(profile 약 1.4 s)와 chain당 .sum() 4회가 있어 60분 model-free 기준 실… |
| VQP-10 | audio_quality를 같은 child(여러 요청을 받는 형태)에서 계산한다: 읽는 곳이 prosody와 assemble뿐이다 | 채택 후보 | B | E0 | L | P2 | profile의 60분 7.49 s에는 `measure_levels` 3.78 s가 들어 있는데 실제 실행에서는 ingest가 `ctx.extras["levels"]`로 넘기므로(audio_quality.py:126) 이 stage의 몫은 약 3.7… |
| LME-10 | 아무도 읽지 않는 f0_track_hz, intensity_track_db 리스트를 기본으로 만들지 않는다 | 채택 후보 | C | E0 | S | P2 | 60분에 round 72만 회 + float 72만 회 + isnan 36만 회로 profiler 없이 0.15-0.2 s(분당 2.5-3.5 ms, MSI에서는 약 5 ms)다: 5분 0.02 s, 100분 0.3-0.5 s이고 GPU 모드에서는 … |
| VQP-06 | child가 stage 14개와 runner를 전부 import한다: pipeline과 pipeline.stages의 registry를 지연시킨다 | 채택 후보 | C | E0 | S | P2 | child import 1.75 s 가운데 prosody에 꼭 필요한 numpy, scipy(등록부 R11: 0.90 s), pydantic schema와 config 몫을 빼면 stage 모듈 몫은 0.1-0.4 s로 추정될 뿐 측정된 적이 없다.… |
| VQP-08 | formant 분석(numpy / LAPACK, GIL 해제)을 보조 스레드로 보내 같은 화자의 Python walk와 겹친다 | 채택 후보 | C | E0 | S | P2 | GPU 모드에서는 prosody가 child(quick meeting 1.69 s, critical path 밖)에서 돌아 wall 이득이 0이다. 화자 1명인 model-free 긴 파일에서만 analyze_voice의 최대 약 1/3(profil… |
| VQP-07 | child 프로세스를 ingest 직후 미리 띄워 인터프리터 시작과 import를 front와 겹친다(header는 STT 시작에 보낸다) | 채택 후보 | C | E0 | M | P3 | GPU 모드에서 child는 STT 시작 뒤 약 3.6 s에 끝나고 STT는 53 s라 wall 이득은 0이다. 기대할 수 있는 것은 R34의 leftover(child가 도는 동안 stt +0.14 s meeting, +0.51 s mix_de)의… |
| LXS-10 | prosody가 화자마다 같은 마스크를 두 번 만들고 화자와 무관한 마스크를 S번 다시 만든다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | O(F) 불리언 연산이 약 5S회에서 S + 2회로 줄어든다. 100분(F = 60만)에서도 수 ms라 마이크로 수준이다. |
| VQP-12 | Burg 마지막 단계의 forward / backward 오차 갱신은 읽히지 않는다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | Burg의 70 pass 중 4 pass(5.7 %)가 없어진다. profile 60분에서 약 0.2-0.3 s다. |
| VQP-15 | _walk step의 미세 비용: np.argmax와 .max()의 Python wrapper, 작은 임시 배열 3개 | 채택 후보(검증 미완) | C | E0 | XS | P2 | step당 약 1-2 µs로, profile 60분에서 0.5-0.9 s(`_walk` 14.4 s의 약 5 %)다. 측정 필요. |
| LXS-05 | ctx.f0_track_hz / intensity_track_db는 src에 읽는 곳이 없는데 프레임마다 Python round로 만들고 자식에서 부모로 피클한다 | 채택 후보(검증 미완) | C | E0 | S | P2 | 런당 `round(float())` 2F회(5분 약 6만 회, 100분 약 120만 회)와 부모 쪽 리스트 unpickle이 없어지고, 부모가 끝까지 들고 있는 float 객체 2F개 대신 배열 16 B × F가 남는다. quick meeting은 … |
| VQP-11 | _periodicity의 중복: frame 3중 gather, pitch용 is_peak 재계산, 누적 에너지의 fancy index 복사 | 채택 후보(검증 미완) | C | E1 | S | P2 | frame gather가 3회에서 1회로, 비교와 where가 절반으로 줄고 fancy 복사 2벌이 없어진다. profile 60분에서 약 1 s(prosody의 2 %)로 추정하고, 30 s block에서 임시가 약 40 MB 준다. |
| VQP-13 | prosody 출력 조립의 원소별 Python: frame마다 round()로 만드는 track list와 bin마다 np.median을 부르는 f0 timel… | 채택 후보(검증 미완) | C | E1 | S | P2 | 60분에 약 0.3-0.6 s(분당 5-10 ms)다. quick meeting에서는 0.05 s 미만이다. |
| VQP-14 | 화자 루프 안에서 다시 계산되는 불변량: overlap_spans() S+1회, 화자 span 2회, vmask 3회, ~overlap과 digital-sile… | 채택 후보(검증 미완) | C | E0 | S | P2 | O((S+1)·D log D + 2·S·D)가 O(D log D + S·D)로 줄고 전체 frame pass가 화자당 약 10회 준다. 100분, 8화자에서 0.05-0.1 s 수준으로 추정한다. |
| VQP-16 | block마다 다시 만드는 것들: resample_poly의 FIR 설계, Gaussian 창, _peak의 float64 임시와 중복 평균 제거 | 채택 후보(검증 미완) | C | E1 | S | P2 | block당 약 0.3-0.5 ms와 block 크기 임시 2벌이 준다. profile 60분에서 0.3-0.4 s 수준이다. |
| VQP-05 | [E3 주의] _walk를 run과 방향을 가로질러 lockstep으로 벡터화한다(bit 동일 불가, 가드와 스칼라 fallback 필요) | 조건부(E3) | C | E3 | L | X | GPU 모드 wall 이득은 0이다(child). lockstep은 step마다 walk당 lag x 한 주기(약 60 x 130 = 7,800 원소) gather가 새로 생겨 스칼라 step(profile 33 µs, 실제 약 20 µs)과 비슷한… |
| VQP-01 | 겹칠 작업이 없는 model-free 실행(60 s 이상)이 child 시작 비용을 그대로 떠안는다: child_worth가 겹침 가능성을 보지 않는다 | 중복 | A | E0 | S | - | LCP-02와 같은 이득이다: 60 s 이상의 model-free 실행마다 child import 1.75 s(MSI, R34)와 pipe 전송분이 critical path에서 빠진다(2분 실행에서 약 46 %, 지시적). |

상태별: 채택 후보 10, 채택 후보(검증 미완) 8, 조건부(E3) 1, 중복 1 (합계 20)

### 6.10.3 채택 후보 상세 (영향 S · A · B)

#### LCP-02 · `Prosody.child_worth` 가 STT 에 일이 있는지 보지 않는다: stt.backend none (model-free) 실행은 child 시작 비용을 임계 경로에서 그대로 낸다
- **등급**: 영향 A · 정확성 E0 · 공수 XS · 우선순위 P0 · 분류 concurrency · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/pipeline/stages/prosody.py:78-80,137-141; src/audioanalizer/pipeline/runner.py:150,167-176,215-225,283-285; src/audioanalizer/pipeline/stages/stt.py:510-516; configs/model_free.yaml:5-6,16-18; tests/test_child_stage.py:93-100,118-129`
- **현재 동작**: `child_worth` 는 `bool(ctx.diar_segments) and ctx.duration_sec >= CHILD_MIN_SEC` 만 본다. model-free 설정은 `stt.backend: none` 이라 Stt 가 곧바로 return 하고(stt.py:512-516) speaker_stt, align, interaction, audio_events 도 거의 0 s 다. 그래서 text_metrics 앞의 join 이 child 의 interpreter 시작 + import(1.75 s, 108 MB [R34]) + pipe + prosody 전체를 기다린다. child 는 `BELOW_NORMAL_PRIORITY_CLASS` 로 돈다. child 가 없던 때에는 prosody 가 `_Beside` thread 에서 바로 시작했다.
- **제안**: `child_worth` 에 `ctx.config.stt.backend != "none"` 조건을 더한다. 더 일반적으로는 runner 가 child 시작 stage 와 자기 자리 사이에 실제로 일하는 stage 가 있는지를 넘겨준다. 조건이 거짓이면 지금의 fallback 경로대로 prosody 가 `_Beside` thread 에서 돈다. 같은 코드, 같은 입력이다.
- **기대 효과**: 60 s 이상의 STT-none 실행마다 child import 1.75 s(MSI, R34) + Popen + 오디오 pipe 전송(60분 230 MB)이 critical path에서 빠진다. 지시적으로 2분 실행은 2.03 + 1.75 s에서 2.03 s로(약 46 %), 20분은 약 7 %, 60분은 약 2-3 % 줄고, child의 108 MB와 오디오 사본도 없어진다. (분석가 원추정: 60 s 이상 오디오의 model-free / STT-none 실행마다 약 1.75 s (child import) + process spawn 이 준다. laptop profile 의 2분 실행은 전체 2.03 s 인데 그중 prosody 가 1.32 s 라, child 경로에서는 wall 이 거의 두 배가 된다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: child 와 inline 은 같은 stage 코드를 같은 입력에 돌리고, tests/test_child_stage.py 가 둘의 출력이 같음을 이미 검증한다. 바뀌는 것은 어느 프로세스에서 도느냐 뿐이다.
- **잃을 수 있는 것**: 없다. GPU 모드와 실제 STT 가 있는 CPU-only 모드는 조건이 참이라 지금과 같다. STT 모델이 모두 load 에 실패하는 드문 경우는 지금처럼 child 를 쓴다.
- **검증 방법**: model_free.yaml 로 2분, 20분 합성 오디오를 child 강제 on/off 로 돌려 출력이 같은지와 wall 을 비교한다. test_e2e_model_free 에 'STT none 이면 child 를 시작하지 않는다' 단언을 더한다.
- **선행 기록**: R34 (60 s 미만의 child 만 다뤘다. STT 가 비는 실행은 재지 않았다) (검증: 일부 선행)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 가능 · 판정 가드 조건부 유지. 사실관계가 맞다: stt.py:512-516이 곧바로 return하고 `_Beside._run` -> `_from_child` -> `child.result()`가 child 전체를 기다린다. R34는 60 s 미만만 다뤘고 이 경로는 잰 적이 없다. 손실 시나리오: `stt.backend: none`인데 audio_events(AST)를 켠 설정에서는 prosody가 thread로 돌아 R34가 없앤 GIL 경합(audio_events 2.78 -> 4.22 s)이 되살아나 느려진다. 그래서 조건은 `stt.backend == "none"`만이 아니라 'child의 시작과 text_metrics 사이에 모델 stage가 하나도 없다'(audio_events backend와 laughter_backend도 none)여야 한다. test_child_stage.py:93-100과 118-129는 Config.model_free()로 child를 기대하므로 child를 강제하는 방식으로 고쳐야 한다. 테스트: 조건별 `_child_stage.start` 호출 횟수와 child on/off의 출력 동일이다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 가능. 독립 추정: quick suite 6개 항목은 모두 STT가 있어 307 s는 변하지 않는다(이득 0 s). `stt.backend: none`이고 60 s 이상인 실행에서만 child 시작 비용이 임계 경로에서 빠진다: import 1.75 s(R34, STT가 도는 중의 값이라 부모가 쉬는 model-free에서는 조금 작을 수 있다) + CreateProcess와 interpreter 시작 약 0.1-0.2 s + 오디오 pipe 전송, 여기서 thread 경로가 interaction과 GIL을 나누는 몫(transcript 없는 60분에서 최대 약 0.16 s)을 빼면 실행당 약 1.5-1.9 s다. laptop profile 기준 2분은 2.03 + 1.75 = 3.78 s에서 2.03 s로(약 46 %), 20분은 1.75 / 25.5 = 약 7 %, 60분은 1.75 / 75.8 = 약 2.3 %다(1회 측정, cProfile, 지시적). 메모리는 합 지표로 child의 108 MB + float32 오디오 사본 4N(60분 230 MB)이 빠진다. 사실은 맞다: stt.py:512-516이 곧바로 return하고 speaker_stt(speaker_stt.py:404)와 audio_events(backend none)도 비므로 `_Beside._run`의 `child.result()`가 child 시작 전체를 기다리며, in-process 경로는 지금의 fallback과 같은 코드라 출력은 E0다(test_child_stage가 bit 단위로 검증한다). 손실 시나리오 1: 조건을 `stt.backend != "none"`만으로 두면 STT none + AST 켠 설정에서 prosody thread가 AST와 GIL을 다퉈 thread 경로 max(약 1.9, 4.22) = 4.22 s 대 child 경로 max(1.75 + 1.87, 2.77) = 3.62 s로 약 0.6 s 느려진다(R34가 없앤 경합의 부활): 조건은 stt, audio_events.backend, laughter_backend가 모두 none일 때에만 child를 끄는 것이어야 한다. 손실 시나리오 2: interaction의 all-pairs 비용은 초선형이라 수 시간짜리 model-free 파일에서 1.75 s를 넘으면 child 쪽이 빨라질 수 있다(100분까지는 R138의 '1 s 미만'으로 안전하다고 보나 확인 불가: 100분 합성 파일로 child on / off의 wall을 재야 한다). 지표 주의: 부모만 재면 prosody 배열(24N 이상)이 부모로 돌아와 늘어난 것처럼 보이므로 main + child 합으로 비교한다. tests/test_child_stage.py:93-100(`Config.model_free()`로 child_worth True를 기대)과 118-129(`seen == ["prosody"]`)는 깨지므로 child를 강제하는 설정으로 고쳐야 하고, 조건별 `_child_stage.start` 호출 횟수 테스트를 더한다. 영향 등급 A는 과대다: GPU와 실제 STT 실행에는 영향이 없는 model-free 전용 이득이다.
- **동일 제안(병합됨)**: VQP-01

#### VQP-02 · child의 답이 4 KB pipe에 막혀 child 프로세스가 STT 내내 살아 있다: reader 스레드로 답을 미리 받아 child를 곧바로 종료시킨다
- **등급**: 영향 A · 정확성 E0 · 공수 S · 우선순위 P0 · 분류 memory-ram · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/_child_stage.py:59-65,81-101,103-113,180-183; src/audioanalizer/pipeline/runner.py:167-171,228-235,284`
- **현재 동작**: child는 측정을 끝내면 `out.write(data)`로 답을 쓴다. 답은 10 ms frame의 f0, intensity list 2개(5분에 3만 개씩)와 Voice, Affect 객체의 pickle이다. 부모는 prosody 자리(align 뒤)에서야 `self.proc.stdout.read()`를 부른다. 답이 Windows 익명 pipe의 기본 버퍼(4 KB)보다 크므로 child는 쓰기에서 막힌 채 STT, speaker_stt, align 동안(quick meeting 약 60 s) 살아 있다. 그동안 import 108 MB [R34], float32 오디오 4·T·sr 바이트(5분 19 MB, 100분 384 MB), 결과를 계속 쥔다.
- **제안**: `Child.__init__`에서 writer 스레드와 같은 방식으로 reader 스레드(`child-stage-recv`)를 띄워 `self.proc.stdout.read()`의 bytes를 보관한다. `result()`는 그 스레드를 join한 뒤 지금과 같은 검사와 `pickle.loads`를 한다. child는 답을 쓰자마자 종료한다. 같은 구조에서 join에 timeout을 두면 멈춘 child가 실행을 붙잡는 일도 막을 수 있다.
- **기대 효과**: child가 STT 시작 + 약 3.6 s에 끝나므로 그 뒤 약 58 s 동안 import 108 MB + float32 오디오(5분 19 MB, 100분 384 MB)가 빠진다: 5분 약 130 MB, 100분 약 0.5 GB다. 다만 R34의 true peak 증가(+321 / +284 MB)는 child의 쉬는 크기(약 130 MB)보다 커서 peak가 child의 계산 구간과 겹치거나 프로세스별 peak의 합으로 잰 것으로 보이며, 그 경우 5분 항목의 측정 peak는 줄지 않는다. (분석가 원추정: child 종료가 STT 시작 + 약 3.6 s(import 1.75 + 측정 1.87)로 당겨진다. 그 뒤 부모의 peak 구간에서 108 MB + 4·T·sr 바이트가 빠진다(5분 약 130 MB, 100분 약 0.5 GB). 'true peak RAM'이 실제로 줄어드는지는 부모 peak 시점과 측정 방식에 달려 있어 측정 필요.; 근거 유형: 측정 필요)
- **무손실 근거**: 같은 bytes를 더 일찍 읽을 뿐이다. unpickle과 `apply`의 시점과 순서는 그대로다.
- **잃을 수 있는 것**: 부모가 답 bytes(5분 약 1 MB, 100분 십수 MB)를 STT 동안 보관한다. reader 스레드가 답 도착 때 한 번 수 ms 동안 GIL을 잡는다. `close()`는 kill 뒤 reader를 join하도록 순서를 지켜야 한다.
- **검증 방법**: test_child_stage.py에 '답을 쓴 child는 `result()` 호출 전에 종료한다(`proc.poll() is not None`)'를 추가하고 기존 fallback 테스트 3종을 유지한다. MSI의 meeting과 100분 파일에서 프로세스 묶음의 동시 peak RAM을 A/B한다.
- **선행 기록**: R34 (true peak RAM +6.4 % / +5.8 %) (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 코드와 일치한다: child는 L181-183에서 답을 쓰고 부모는 prosody 자리의 `_Beside._run`(runner.py:171)에서야 `stdout.read()`를 부른다. subprocess의 Windows pipe는 기본 크기(4 KB)이고 답(프레임 list 2개만 5분에 약 0.5 MB)이 그보다 커서 child는 write에서 막힌다. 같은 bytes를 일찍 읽을 뿐이고 unpickle과 apply의 시점은 그대로라 E0다. 가드: `close()`는 kill -> reader join(timeout) -> pipe close 순서로 하고(읽는 중인 BufferedReader를 다른 스레드가 닫지 않게), 스레드 시작이 실패하면 이미 만든 Popen을 닫는다(지금의 `start()`는 예외를 삼켜 child가 남는다). 부모가 보관하는 답은 100분에 약 11 MB다. 테스트: `result()` 전에 `proc.poll() is not None`이 되는지와 기존 fallback 3종이다. 먼저 MSI에서 부모와 child의 동시 RSS 시계열로 peak 시점을 확인한다(5분과 긴 파일).
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 없을 것으로 예상(테스트 필요). 독립 추정: 시간 이득은 0 s다. child는 STT 시작 + 약 3.6 s(import 1.75 + prosody 1.87)에 답을 쓰고, 부모는 stt 53.15 + speaker_stt 8.31 + align 뒤인 약 61.5 s에 읽으므로 약 58 s 동안 child가 import 108 MB + float32 오디오 4N(5분 19 MB, 100분 384 MB) + 결과 객체를 쥔 채 막혀 있다: 5분 약 130 MB, 100분 약 0.5 GB의 동시 메모리가 그 구간에서 빠진다. 그러나 campaign의 측정값 `peak_rss_mb`는 ab_run.py에서 main의 PeakWorkingSetSize + child peak의 합(prior_art.md:42)이고 child의 peak(R34: 5300 - 4979 = 321 MB = 108 + 19 + 24N 115 + 임시 약 79)는 계산 중에 생기므로, 이 지표로는 이득이 0이고 오히려 부모가 답 bytes(5분 약 0.55 MB, 100분 약 11 MB)를 STT 동안 쥐어 +0.01 % 수준으로 늘 수 있다. 실제 동시 peak는 부모의 peak가 STT + 3.6 s 뒤에 있을 때에만 최대 130 MB(5300의 2.5 %) 줄며, 이는 확인 불가다(시계열 측정 필요). 사실관계는 맞다: subprocess는 Windows에서 `CreatePipe(None, 0)`(기본 4 KB)을 쓰고 답(5분에 float 3만 개 list 2개, 약 0.5 MB)이 그보다 커서 child는 `out.write`에서 막힌다. 가장 강한 반론은 이득이 지금의 측정 지표(peak의 합)에 전혀 나타나지 않는다는 점이다: 채택하려면 부모 + child의 동시 RSS 시계열을 먼저 재야 하고, 지표상으로는 부모가 답 bytes를 보관하는 만큼 미세하게 늘어난다. `test_a_child_whose_answer_is_cut_short_gives_none`(tests/test_child_stage.py:201-206)은 `child.proc.stdout.read(3)`으로 답을 직접 깎는데, reader 스레드가 BufferedReader의 lock을 쥐고 끝까지 읽으므로 이 테스트는 그대로는 실패한다: 잘린 답을 만드는 방식을 바꿔 다시 써야 하며 '기존 fallback 테스트 3종 유지'는 그대로는 성립하지 않는다. 같은 이유로 `close()`가 읽는 중인 stdout을 닫으면 lock에서 멈추므로 kill -> reader join -> close 순서가 필수이고, reader 스레드 시작이 실패하면 이미 띄운 Popen을 kill하고 닫아야 한다. 제안에 덧붙은 join timeout은 이 변경에서 빼야 한다: BELOW_NORMAL로 도는 느리지만 살아 있는 child를 죽이고 prosody를 부모에서 다시 돌리게 되어 속도 손실이 생긴다. 기존 최적화(gc freeze, prefetch, 탐지 Whisper)와의 충돌은 없고, 답 도착 때의 읽기(수 ms)는 GPU-bound인 탐지 구간으로 옮겨질 뿐이다.

#### VQP-03 · 전체 파일 float64 배열 3개(x, x_lvl, x_f0)가 f0_track 동안 동시에 살아 있다: 호출 순서를 바꾸고 일찍 놓는다
- **등급**: 영향 A · 정확성 E0 · 공수 S · 우선순위 P0 · 분류 memory-ram · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/pipeline/stages/prosody.py:147,150-154,184-218; src/audioanalizer/dsp.py:146-177,183-203,227-241`
- **현재 동작**: `x = np.asarray(ctx.audio, dtype=np.float64)`(ctx.audio는 float32, base.py:105)가 stage 끝까지 살아 있다. `_whole_file_tracks`에서 `x_lvl = dc_block(x)`와 hum이 있을 때의 `x_f0 = notch(x_lvl)`가 각각 전체 길이 float64 배열을 새로 만든다. `f0_track`이 도는 동안 x, x_lvl, x_f0와 x_lvl의 view를 쥔 `background`가 모두 살아 24·T·sr 바이트다(16 kHz: 5분 115 MB, 60분 1.38 GB, 100분 2.3 GB; hum이 없으면 16·T·sr). x는 `_whole_file_tracks` 뒤에 쓰이지 않는데도 voice-quality future를 기다리는 동안 남는다.
- **제안**: float64 변환을 `_whole_file_tracks`의 지역 변수로 옮긴다. 순서는 `raw = rms_db_track(x)` → `x_lvl = dc_block(x)` → `intensity = ac_level_db_track(x, ..., filtered=x_lvl)` → `del x` → hum이 있으면 `x_f0 = notch(x_lvl, ...)` 뒤 `del background, x_lvl` → `filtered`, `level`, `floor`, `f0_track(x_f0)`로 바꾼다. audio_quality가 None일 때의 `hum_frequency_hz(x)`는 x가 살아 있는 첫 구간에서 계산한다.
- **기대 효과**: hum이 있으면 stage peak가 24N에서 16N으로 8N 바이트 준다(5분 38 MB, 60분 461 MB, 100분 768 MB: 산술이 맞고 TARGET_SR = 16000이다). hum이 없는 보통 파일은 dc_block과 intensity 구간에 x와 x_lvl이 함께 필요해 명목 peak 16N이 그대로이고, 16N인 시간이 줄고 track 뒤에 x 8N이 남지 않게 될 뿐이다. (분석가 원추정: f0_track 구간의 동시 배열이 3개에서 1개로 준다(hum 없음: 2개에서 1개). stage peak는 hum이 있을 때 최소 8·T·sr 바이트(5분 38 MB, 60분 461 MB, 100분 768 MB) 줄고, hum이 없을 때는 f0_track 내부 임시만큼(최대 8·T·sr) 준다. child와 model-free in-process 실행 모두 해당한다.; 근거 유형: 정적 추정)
- **무손실 근거**: 각 함수가 받는 입력 배열과 인자가 같다. 서로 독립인 호출의 순서와 배열 해제 시점만 바뀐다.
- **잃을 수 있는 것**: 없음(값 동일). ctx.audio가 이미 float64인 입력에서는 `np.asarray`가 같은 객체를 돌려주어 del의 효과가 없을 뿐이다.
- **검증 방법**: 옛 `_whole_file_tracks`를 tests/test_speed_equivalence.py에 보관하고 hum 유무 신호에서 `_Tracks`의 배열 5개를 `array_equal(equal_nan=True)`로 비교한다. tracemalloc peak를 전후 비교하고 MSI에서 child의 peak working set을 잰다.
- **선행 기록**: R34 (child 108 MB), R134 (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 구성상 없음 · 판정 유지. x가 `__call__`의 지역 변수로 stage 끝까지 남고 `_whole_file_tracks` 뒤에 쓰이지 않는다는 점, f0_track 동안 x, x_lvl, x_f0가 함께 사는 점은 코드와 일치한다. 'hum이 없을 때 최대 8N이 준다'는 문장은 부정확하다: 재배치 뒤에도 dc_block(x + out)과 `ac_level_db_track(x, filtered=x_lvl)`에서 16N이 필요하다. 보통 파일에서 실제 peak를 낮추려면 x로 raw track 두 개(f0_win, 0.03 s)를 먼저 뽑고 dc_block을 block 단위 in-place(`out=`)로 돌리는 확장이 필요하다(같은 연산과 순서이므로 E0, peak 8N). 가드: hum fallback `hum_frequency_hz`는 지금처럼 float64 x로 계산하고(float32로 넘기면 E2가 된다), 호출자가 x를 쥐지 않게 변환을 함수 안으로 옮긴다. 순수 함수의 호출 순서와 해제 시점만 바뀌므로 값은 같다: 옛 함수와 `_Tracks` 5개 배열의 array_equal, tracemalloc peak 전후를 본다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 허용 · 손실 구성상 없음. 독립 추정: 시간 이득은 0 s, 메모리만이다. 발견과 1차 검증의 계산은 `frame_signal`의 `np.pad`(dsp.py:140)가 호출마다 전체 길이 float64 사본(8N)을 만든다는 점을 빠뜨렸다: 지금의 peak는 f0_track 구간에서 hum 없음 x + x_lvl + xp = 24N, hum 있음 32N이고 여기에 block 임시 T가 더해진다(R34의 child peak 321 MB = 108 + 19 + 24N 115 + T 약 79로 맞는다). 제안한 순서 그대로면 `ac_level_db_track(x, filtered=x_lvl)` 안의 rms_db_track이 x와 x_lvl이 살아 있는 채로 또 pad하므로 새 peak는 max(24N, 16N + T)다: 5분은 194 -> 156 MB로 38 MB(8N) 줄지만 긴 파일은 hum 없음에서 T(약 80 MB)만, hum 있음에서 8N + T만 준다. intensity를 `rms_db_track(x)` -> `dc_block` -> `del x` -> `rms_db_track(x_lvl)` -> `np.minimum`으로 풀어 쓰면(같은 호출, E0) peak가 16N + T가 되어 hum 없음 8N(60분 461 MB, 100분 768 MB), hum 있음 16N(60분 922 MB, 100분 1.54 GB)이 준다. 5분 meeting의 지표로는 약 38 MB(5300 MB의 0.7 %)다. 값은 구성상 같다: rms_db_track, dc_block, notch, hum_harmonics_hz, f0_track 모두 입력을 바꾸지 않는 순수 함수이고(dsp.py:146-241, 312-370) 서로 독립인 호출의 순서와 해제 시점만 바뀌며, `_piece_measures` 스레드는 x가 아니라 ctx.audio(float32)의 view만 읽는다. 교정 1: 현재 peak는 16N / 24N이 아니라 24N / 32N이고, 제안 순서만으로는 보통(hum 없는) 긴 파일의 peak가 24N에 머문다: 위의 intensity 분해를 함께 넣어야 주장한 이득이 나온다. 교정 2: 1차 검증의 in-place dc_block 확장은 pad 사본 때문에 16N 아래로 내려가지 못하고('peak 8N'은 틀렸다), ctx.audio가 float64인 입력에서는 `np.asarray`가 같은 객체를 돌려주어 원본 오디오를 망가뜨리므로 넣지 않는다. 가드: float64 변환은 반드시 `_whole_file_tracks` 안에서 한다(호출자가 만든 배열을 인자로 넘기면 caller 쪽 참조가 남아 `del`이 무효일 수 있다; 호출자는 prosody.py:161 한 곳뿐이다), `len(x)`는 del 전에 잡아 두고, audio_quality가 None일 때의 `hum_frequency_hz`는 지금처럼 float64 x로 계산한다. 테스트: 옛 함수와 `_Tracks` 배열의 array_equal(hum 유무, f0가 예외를 내는 설정 포함)과 tracemalloc peak의 전후 비교다. 기존 최적화(R133-R135, child)와 충돌이 없고 child의 peak를 직접 낮춘다.

#### VQP-09 · _periodicity가 30 s block의 frame 전부를 한 번에 FFT한다: 행 묶음(예: 256)으로 나눠 임시 메모리와 캐시 부담을 줄인다
- **등급**: 영향 B · 정확성 E1 · 공수 S · 우선순위 P1 · 분류 memory-ram · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/voice_quality.py:45,86,270-281,299-329`
- **현재 동작**: `_periodicity`는 block(BLOCK_SEC 30 s 이하)의 활성 frame 전부를 한 번에 `_ncc`에 넣는다. 16 kHz에서 2,997 frame × 폭 543(nfft 576)이면 `spec`, `ref`, 곱, `irfft` 출력, `seg*seg`, `cumsum`, `sq`가 각각 13-14 MB여서 block당 동시 임시가 약 100 MB이고, 화자 스레드 최대 4개가 겹친다. dsp.f0_track은 같은 이유로 512 frame 단위로 나뉘었으나 [R134] voice_quality는 그대로다. piece가 수 초인 회의에서는 해당이 없다.
- **제안**: 활성 frame을 `_NCC_BATCH_ROWS`(예: 256, `BURG_BATCH_ROWS`와 같은 근거) 단위로 gather → `_ncc` → `_best_local_max` → `_refine_peaks`까지 돌려 행별 결과(lag, r, has)를 미리 잡은 배열에 채운다. 그 뒤의 `margin`, run, median 단계는 그대로 둔다.
- **기대 효과**: 16 kHz 30 s block에서 스레드당 동시 임시는 약 107 MB다(frames 13 + seg 13 + spec / ref 각 13.9 + irfft 13.8 + seg*seg / cumsum / sq 각 13 + den 계열). 제안대로면 L310의 frames 13 MB와 L311의 abs 임시 12.8 MB가 남아 약 22-35 MB가 되고, q까지 행 묶음으로 계산해야 약 10 MB가 된다. 속도와 기록된 peak RAM에 주는 영향은 측정 전에는 알 수 없다. (분석가 원추정: 긴 piece(독백, 강의)에서 스레드당 임시가 약 100 MB에서 약 10 MB로 준다(4 스레드면 약 360 MB). 캐시에 맞는 FFT로 속도 이득도 가능하나 측정 필요.; 근거 유형: 정적 추정)
- **무손실 근거**: rfft, irfft, cumsum, 비교, argmax는 모두 행별 연산이라 묶음 크기와 무관하다(R134의 'any size gives the same values'와 같은 논거). `_sinc_peak`의 matmul 행 독립성만 테스트로 확인한다.
- **잃을 수 있는 것**: 짧은 piece에서는 이득이 없다(행 수가 묶음 크기 이하면 루프가 한 번만 돈다). matmul이 행 수에 따라 달라지면 그 호출만 전체 행으로 유지해야 한다.
- **검증 방법**: 묶음 크기 1, 7, 256, 전체에서 `_Track`의 배열 3개를 `array_equal(equal_nan=True)`로 비교한다. 30 s 연속 발성을 4 스레드로 돌려 tracemalloc peak와 시간을 잰다.
- **선행 기록**: R134 (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. width 543, nfft 576, 2,997 frame, 배열당 13-14 MB는 계산해 확인했다. spec과 ref는 _ncc가 끝날 때까지 살아 있어 약 100 MB라는 값이 맞다. 같은 기법이 dsp.f0_track에는 R134로 채택되었으나 _periodicity는 다뤄진 적이 없다. 가드 두 가지가 필요하다. (1) `_sinc_peak`의 matmul은 행 수에 따라 BLAS 경로가 달라질 수 있고 argmax grid point가 뒤집히면 f0가 0.05 sample 단위로 바뀌므로, 묶음 안에서는 take_along_axis로 17-tap 창만 (n_active, 17) 배열 두 개(각 약 0.4 MB)에 모으고 `_sinc_peak`는 지금처럼 전체 행으로 한 번 부른다. 그러면 그 호출은 입력과 shape가 지금과 같다. (2) scipy.fft는 여러 행을 SIMD lane으로 함께 처리할 수 있으므로 묶음 크기를 16의 배수(256)로 고정해 각 행의 lane 배치가 전체 호출과 같게 한다. mean(axis=1), cumsum, 나눗셈, _best_local_max는 행별 연산이다. 테스트는 묶음 256과 전체에서 _Track 3개 배열을 array_equal(equal_nan=True)로 비교하고(1과 7은 lane 의존성 진단용), 수 초짜리 piece와 30 s block에서 시간이 늘지 않는지 MSI에서 확인한다. VQP-11과 같은 줄(L310-316)을 고치므로 한 번에 설계한다.

#### VQP-04 · add_chain / _cycle_peaks를 chain마다가 아니라 block마다 한 번에 처리한다(chain별 합의 순서는 유지)
- **등급**: 영향 B · 정확성 E1 · 공수 M · 우선순위 P2 · 분류 vectorization · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/voice_quality.py:227-238,362-398,413-427,446`
- **현재 동작**: `_collect_periods`가 chain마다 `stats.add_chain(chain, xr, sr)`을 부른다. 그 안에서 평균 약 27 mark짜리 배열에 numpy 호출 수십 회가 돈다(`np.diff`, 비교, `np.r_` 2회, `_cycle_peaks`의 `reduceat`, `np.repeat`, `np.unique(return_index)`, `_sinc_peak`). laptop profile 60분에서 add_chain은 16,493회, 누적 10.0 s(그중 `_cycle_peaks` 6.5 s)로 prosody 47.9 s의 21 %이고 거의 전부 호출 오버헤드다. `_run_marks`가 이미 만든 `abs_x`(L446)를 `_cycle_peaks`가 chain마다 `np.abs(x)`로 다시 만든다(L231).
- **제안**: block(30 s 이하) 단위로 chain을 모아 처리하는 `add_chains(chains, r0s, r1s, x_block)`을 만든다. mark는 run 기준 상대 좌표 그대로 이어 붙이고(절대 좌표로 옮기면 diff의 반올림이 달라진다) chain 경계를 넘는 diff와 pair를 마스크로 뺀다. `bounds`에만 정수 r0를 더해 block의 `np.abs(x)` 한 벌에 `np.maximum.reduceat`를 한 번 적용하고, tap index의 clip은 run별 [r0, r1-1]로 한다. 첫 최댓값 위치는 `np.unique` 대신 `seg_id[hits]`가 바뀌는 자리로 고른다. 부동소수 합 4개는 압축한 배열의 chain별 연속 slice에 `.sum()`을 chain 순서로 불러 지금과 같은 순서로 누적한다(`np.add.reduceat`는 결합 순서가 다를 수 있어 쓰지 않는다).
- **기대 효과**: profile의 10.0 s는 cProfile 과대(1.3-2배)와 완전 유성 합성음을 포함하고, chain별로 남겨야 하는 _sinc_peak(profile 약 1.4 s)와 chain당 .sum() 4회가 있어 60분 model-free 기준 실제 절감은 약 3-5 s(audio 1분당 0.05-0.08 s)로 본다. quick suite와 GPU 모드의 wall 이득은 0이다(child, prosody 1.69 s). (분석가 원추정: numpy 호출이 chain당 수십 회에서 block당 수십 회 + chain당 4회로 준다. profile 기준 10.0 s에서 약 1 s로, 60분 합성음에서 약 9 s(prosody의 약 19 %)다. 프로파일러 과대가 섞인 지시적 수치다. GPU 모드 wall에는 영향이 없다(child가 STT 옆에서 돈다).; 근거 유형: 로그에서 유도)
- **무손실 근거**: 원소별 연산(뺄셈, 나눗셈, 비교, max)은 위치와 무관하게 같은 값을 낸다. 합은 같은 내용의 연속 배열에 같은 `.sum()`을 같은 순서로 쓴다. `_sinc_peak`의 `windows @ _SINC_W.T`가 행 수와 무관하게 행별로 같은 bit인지는 테스트로 증명해야 하고, 아니면 그 한 줄만 chain별 호출로 남긴다.
- **잃을 수 있는 것**: BLAS matmul이 행 수에 따라 마지막 bit가 달라지면 shimmer의 `factor <= 1.6` 판정이 이론상 바뀔 수 있다(위 대안으로 차단). chain 경계 마스크를 잘못 쓰면 jitter 쌍 수가 달라진다(옛 함수와의 완전 일치 테스트로 차단).
- **검증 방법**: 옛 `add_chain`을 test_speed_equivalence.py에 두고 합성 glottal pulse와 EN2002a 10분에서 `_PeriodStats` 8개 필드를 `==`로 비교한다. `_sinc_peak`의 행별 호출과 일괄 호출을 `array_equal`로 비교한다. child의 prosody seconds 타이머로 시간을 본다.
- **선행 기록**: R137 (open lead 21), R136 (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 과대 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 호출 구조, 16,493회 / 10.0 s / _cycle_peaks 6.5 s, chain당 평균 약 27 mark, L231의 np.abs(xr) 재계산은 모두 코드와 profile에 맞다. 다만 chain은 run당 거의 1개(16,493 / 16,182)여서 abs 중복은 사실상 run당 2회다. registry에는 open lead 21(R137)로 이름만 있고 구현이나 거절 기록은 없다. 손실 시나리오 세 가지를 가드해야 한다. (1) `windows @ _SINC_W.T`는 행 수에 따라 BLAS 경로가 바뀔 수 있어(1행 chain은 gemv, OpenBLAS의 small-matrix kernel 임계) 한 기계의 테스트로는 행 독립성을 증명할 수 없으므로 _sinc_peak는 조건 없이 chain별로 같은 shape로 호출한다. (2) L387의 chain별 early return(len < 3 또는 bounds 비증가)은 jitter 합을 더한 뒤에 일어나므로 chain 단위로 그대로 재현하고, 해당 chain은 reduceat 전에 뺀다. (3) chain 경계의 가짜 diff가 0이나 음수면 ratio에서 지금은 없는 RuntimeWarning이 나오므로(warning을 error로 올린 환경에서는 STAGE_FAILED) 유효 위치만 압축한 뒤 계산한다. 합은 제안대로 압축 배열의 chain별 연속 slice에 .sum()을 chain 순서로 불러야 pairwise 합의 길이와 순서가 같다. 테스트는 옛 add_chain과 _PeriodStats 8개 필드를 `==`로 비교하되 2-mark chain, 3-mark chain, bounds 비증가 chain, 한 run의 여러 chain, 인접 run의 겹치는 xr을 포함한다.

#### VQP-10 · audio_quality를 같은 child(여러 요청을 받는 형태)에서 계산한다: 읽는 곳이 prosody와 assemble뿐이다
- **등급**: 영향 B · 정확성 E0 · 공수 L · 우선순위 P2 · 분류 architecture · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/audio_quality.py:115-237 (ctx.extras 126,227-228; speech_regions 243); src/audioanalizer/pipeline/stages/ingest.py:84-86; src/audioanalizer/pipeline/stages/prosody.py:124,150-154; src/audioanalizer/pipeline/stages/assemble.py:51,137; src/audioanalizer/pipeline/runner.py:144-150`
- **현재 동작**: `ctx.audio_quality`를 읽는 곳은 prosody(hum, prosody.py:151-152)와 assemble(assemble.py:51)뿐인데 audio_quality는 VAD 뒤 main thread에서 inline으로 돈다. MSI meeting에서 0.36-0.65 s [R30], laptop model-free profile에서 20분 2.66 s, 60분 7.49 s다. child 프로토콜은 요청 1개, 응답 1개여서 한 stage만 태울 수 있다.
- **제안**: 프로토콜을 길이 접두 메시지 여러 개로 넓힌다. 같은 child가 (1) VAD 직후 audio와 audio_quality가 읽는 필드를 받아 audio_quality를 계산해 답하고, (2) STT 시작에 diar_segments를 받아 child 안의 audio_quality 결과로 prosody를 계산해 답한다. 부모는 audio_quality의 필드와 경고를 제 자리 순서로 `apply`한다. 오디오는 한 번만 보낸다.
- **기대 효과**: profile의 60분 7.49 s에는 `measure_levels` 3.78 s가 들어 있는데 실제 실행에서는 ingest가 `ctx.extras["levels"]`로 넘기므로(audio_quality.py:126) 이 stage의 몫은 약 3.7 s(run의 5 %, 지시적)다. GPU 모드의 5분 항목은 main이 pyannote를 약 4 s 기다려 이득이 0이지만, 긴 파일에서는 VAD가 길어져 main이 front를 묶으므로 MSI 0.36-0.65 s / 5분을 늘려 100분에 약 7-13 s(전체의 1 % 미만)가 빠질 수 있다(미측정). (분석가 원추정: model-free 긴 파일에서 audio_quality가 diarization(60분 10.97 s)과 겹쳐 60분에 약 7.5 s(run 74.0 s의 10 %, profile 지시적)가 빠진다. GPU 모드에서는 main이 pyannote를 기다리는 구간이라 critical path 이득은 GIL 양보분뿐이다(측정 필요, 0-0.4 s).; 근거 유형: 측정 필요)
- **무손실 근거**: 같은 stage 코드가 같은 입력으로 child에서 돈다(prosody child와 같은 논거이고 test_child_stage 방식으로 증명한다).
- **잃을 수 있는 것**: audio_quality가 읽는 필드를 `child_reads`에 빠짐없이 적어야 한다(이 단위에서 audio_quality.py 본문은 읽지 않았다: 가정). child가 front부터 살아 RAM 108 MB와 오디오가 front에 더해진다. 두 단계의 inline fallback을 모두 유지해야 한다.
- **검증 방법**: test_child_stage에 audio_quality의 'child 결과 = inline 결과'와 '적힌 필드만 읽고 쓴다' 테스트를 추가한다. model-free 20분, 60분과 meeting에서 wall과 front를 A/B한다.
- **선행 기록**: R36 (SET ASIDE, 'kept for later'), R34 (검증: 일부 선행)
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 가능 · 판정 가드 조건부 유지. 읽는 곳이 prosody(hum)와 assemble뿐이라는 주장은 Grep으로 확인했다(`audio_quality`는 prosody.py:151-152와 assemble.py:51, `loudness_short_term`은 assemble.py:137). 틀린 점: audio_quality는 Context 필드 말고도 `ctx.extras`의 levels(pop), stereo_correlation, effectively_mono와 speech_regions를 읽으므로 `child_reads` 방식만으로는 안 되고 levels 객체의 pickle 왕복을 테스트해야 한다. 손실 시나리오: model-free 짧은 파일은 child 시작 1.75 s가 audio_quality(2분 0.24 s)보다 커서 느려지고 LCP-02(model-free에서 child 끄기)와 방향이 충돌한다. 가드: 긴 파일에만 쓰는 길이 임계값, 경고와 stage_times의 나열 순서 유지, 두 stage의 inline fallback이다. R36(set aside)과 open lead 23의 범위이며 30분 이상 파일에서 front를 main이 묶는지부터 잰다. 더 단순한 대안은 STT 시작의 같은 child가 audio_quality와 prosody를 차례로 계산하는 요청 하나짜리 형태다.

### 6.10.4 채택 후보 (영향 C: 미세 최적화 · 코드 건강)

#### LME-10 · 아무도 읽지 않는 f0_track_hz, intensity_track_db 리스트를 기본으로 만들지 않는다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 data-structure · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/pipeline/stages/prosody.py:125-126,132-133,170-171; src/audioanalizer/pipeline/base.py:132-133`
- **내용**: prosody는 프레임마다 `round(float(v), 2)`로 두 리스트를 만든다(분당 6,000개씩, 100분에 60만 개씩). src에서 이 두 필드를 읽는 곳은 없다(Grep: base.py의 선언과 prosody.py의 쓰기뿐이고 text_metrics는 `syllable_nuclei_sec`만 읽는다). 출력 스키마에도 없다. 그런데 `child_writes`에 있어 자식에서 pickle되고 부모에서 다시 풀린다. 읽는 쪽은 테스트뿐이다(test_prosody.py, test_speed_equivalence.py:386). → `Prosody`에 클래스 속성(예: `frame_tracks = False`)을 두고 꺼져 있으면 170-171행을 건너뛰어 두 필드를 빈 리스트로 둔다. 두 트랙을 검사하는 테스트는 속성을 켜고 돌린다. `syllable_nuclei_sec`와 `frame_sec`은 그대로 만든다.
- **효과와 무손실 근거**: 60분에 round 72만 회 + float 72만 회 + isnan 36만 회로 profiler 없이 0.15-0.2 s(분당 2.5-3.5 ms, MSI에서는 약 5 ms)다: 5분 0.02 s, 100분 0.3-0.5 s이고 GPU 모드에서는 child 안이라 wall에 안 보인다. critical path에 닿는 것은 부모의 unpickle(100분에 float 120만 개, 수십 ms)과 inline 모드뿐이다. 메모리는 100분에 프로세스당 list 약 38 MB와 pickle 약 11 MB다. (정적 추정) / 두 필드는 JSON에 쓰이지 않고 어떤 스테이지도 읽지 않으므로 출력이 같다. 켰을 때의 값은 지금 코드 그대로다.
- **검증 판정**: 사실 확인 · 이득 과대 · 손실 가능 · 판정 가드 조건부 유지. Grep으로 확인했다: src에서 두 필드는 base.py의 선언과 prosody.py의 쓰기뿐이고 schema와 assemble에 없으며 읽는 쪽은 테스트(test_prosody.py, test_speed_equivalence.py:386)뿐이다. 제안의 결함: child는 `type(stage)()`를 모듈 이름으로 새로 만들므로(_child_stage.py:164) 부모에서 켠 클래스 속성이 child에 전달되지 않아 child와 inline의 결과가 달라진다. 스위치는 header로 건너가는 config에 둬야 한다(`analysis.thresholds`만 JSON에 실리므로 출력은 불변이다). 또 `provides`가 두 이름을 계속 광고하면 `run(stages=...)`로 넣은 사용자 stage가 조용히 빈 list를 받는다: 꺼졌을 때 provides와 child_writes에서 빼거나 지연 생성으로 바꾼다. LXS-05와 같은 변경이라 합쳐야 하고 채택하면 VQP-13의 track list 부분은 무의미해진다. 테스트: 켠 상태의 기존 테스트와, 끈 상태와 켠 상태의 전체 JSON 동일이다.

#### VQP-06 · child가 stage 14개와 runner를 전부 import한다: pipeline과 pipeline.stages의 registry를 지연시킨다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 import-startup · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/__init__.py:1-2; src/audioanalizer/pipeline/runner.py:33; src/audioanalizer/pipeline/stages/__init__.py:3-34; src/audioanalizer/_child_stage.py:155,161-164`
- **내용**: child가 header를 unpickle할 때(L155) diarization 세그먼트의 클래스가 `pipeline.base`에 있어 `audioanalizer.pipeline` 패키지가 import된다. 그 `__init__`이 `runner`를, runner가 `pipeline.stages`를 import하고, 그 `__init__`이 stage 모듈 14개 전부(stt, speaker_stt, stt_models, text_metrics와 text.*, ingest와 media, audio_events와 laughter 등)를 import해 `DEFAULT_STAGES` 객체 13개를 만든다. prosody에 필요한 것은 config, schema.output, pipeline.base, dsp, voice_quality뿐이다. child의 import는 1.75 s, 108 MB [R34]이고 그중 불필요한 몫은 측정된 적이 없다. → `pipeline/__init__.py`의 `run`과 `pipeline/stages/__init__.py`의 `DEFAULT_STAGES`를 모듈 `__getattr__`(PEP 562)로 지연시킨다. 첫 접근 때 한 번 만들어 모듈 globals에 저장해 tuple과 stage 객체의 identity를 지킨다. 부모는 runner가 곧바로 접근하므로 지금과 같은 것을 import한다.
- **효과와 무손실 근거**: child import 1.75 s 가운데 prosody에 꼭 필요한 numpy, scipy(등록부 R11: 0.90 s), pydantic schema와 config 몫을 빼면 stage 모듈 몫은 0.1-0.4 s로 추정될 뿐 측정된 적이 없다. child는 GPU 모드에서 critical path 밖(STT 53 s 대 child 3.6 s)이고 LCP-02를 넣으면 model-free에서는 child가 아예 없으므로 wall 이득은 0이며, 남는 것은 child RSS 수-수십 MB와 다른 코어의 CPU 시간뿐이다. (측정 필요) / 같은 모듈 코드가 같은 내용으로 실행되고 import 시점만 달라진다. child는 쓰지 않는 모듈을 건너뛸 뿐이다.
- **검증 판정**: 사실 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. import 사슬(pipeline/__init__.py:2 -> runner.py:33 -> stages/__init__.py:3-34, 모듈 14개와 stt_models, 객체 13개)은 코드와 일치한다. 다만 stage 모듈의 top-level import에는 torch가 없고 자체 모듈(stt_models, text.*, media, laughter)뿐이라 불필요한 몫은 작을 것이다(R11, open lead 14는 이름만 올리고 자른 적이 없다). 가드: DEFAULT_STAGES를 lock 아래에서 한 번만 만들어 globals에 저장한다(테스트 6개 파일이 DEFAULT_STAGES[1:]의 identity에 기댄다). `__getattr__`가 submodule 속성 접근(`stages.stt`)도 처리해야 하고 `__all__`용 TYPE_CHECKING import가 필요하다. stage 모듈(media, laughter, text.sentiment)의 import 부작용은 이번에 읽지 않아 확인 불가이며 test_child_stage.py:62-75의 bit 비교로 막는다. 먼저 `-X importtime` 전후를 재고, 0.1 s와 10 MB에 못 미치면 버린다.

#### VQP-08 · formant 분석(numpy / LAPACK, GIL 해제)을 보조 스레드로 보내 같은 화자의 Python walk와 겹친다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 concurrency · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/voice_quality.py:126-134,591-611; src/audioanalizer/pipeline/stages/prosody.py:158-160,249`
- **내용**: block마다 `_periodicity` → `_collect_periods`(Python walk, GIL 점유) → `_formants`(resample_poly, Burg의 einsum과 곱셈, `np.linalg.eigvals`: 큰 배열에서 GIL을 놓는다)가 한 스레드에서 차례로 돈다. profile 60분에 `_formants` 누적 14.4 s, `_collect_periods` 17.6 s다. 화자 수가 `cpu_threads()`보다 적으면(특히 1명) 코어가 남는데도 formant가 walk 뒤에 줄을 선다. → `analyze_voice`에서 block의 `_formants(x, sr, centres)`를 worker 1-2개짜리 pool에 제출하고 future를 block 순서로 모아 `np.concatenate`한다. 대기 중인 future를 2개로 제한해 block 배열 보유량을 묶는다. `AUDIOANALIZER_CPU_THREADS=1`이면 지금처럼 inline으로 돈다.
- **효과와 무손실 근거**: GPU 모드에서는 prosody가 child(quick meeting 1.69 s, critical path 밖)에서 돌아 wall 이득이 0이다. 화자 1명인 model-free 긴 파일에서만 analyze_voice의 최대 약 1/3(profile 14.4 / 42 s, 합성음 기준)이 상한이고, walk 스레드와의 GIL 주고받기 때문에 실제 값은 0이나 음수일 수도 있다. (측정 필요) / 같은 함수가 같은 입력으로 돌고 결과를 block 순서로 잇는다.
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 가능 · 판정 가드 조건부 유지. 코드 사실(L126-134의 직렬 순서, profile의 14.4 s와 17.6 s)은 맞다. 그러나 분모 42 s는 자식 함수 세 개의 합이고 profile의 analyze_voice 행은 23.5 s여서 profile 자체가 스레드 때문에 일관되지 않으며, resample_poly / einsum / eigvals의 GIL 해제는 이 감사에서 확인 불가다(.venv 열람 금지). 출력은 같은 함수와 같은 입력을 block 순서로 잇는 것이라 E0이고, R135의 thread 수 동등성 테스트와 같은 형태로 증명할 수 있다. 손실 가능성은 속도와 메모리 쪽이다: Burg는 256행 batch마다 numpy 호출 약 80회로 GIL을 다시 잡아야 하고 walk는 step마다 np.correlate에서 GIL을 놓으므로 수십 µs 단위의 스레드 전환이 walk를 늦출 수 있다(R34의 audio_events 2.78 -> 4.22 s, R37과 같은 계열이며 R136의 거절 사유가 handoff 비용으로 일부 남는다). 화자 4명 이상에서는 스레드가 최대 4 + 8개로 늘고 block당 frame 임시 약 13-26 MB가 겹친다. 가드: 화자 수가 cpu_threads()보다 적을 때만 worker 1개, AUDIOANALIZER_CPU_THREADS=1이면 inline, 대기 future 1-2개. 먼저 MSI에서 1명 / 3명 / 10명 model-free와 child 모드의 STT wall을 재고, 어느 항목도 느려지지 않을 때만 채택한다.

#### VQP-07 · child 프로세스를 ingest 직후 미리 띄워 인터프리터 시작과 import를 front와 겹친다(header는 STT 시작에 보낸다)
- **등급**: 영향 C · 정확성 E0 · 공수 M · 우선순위 P3 · 분류 concurrency · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/_child_stage.py:38-39,45-65,148-164; src/audioanalizer/pipeline/runner.py:215-225,280,290-293`
- **내용**: child는 STT 단계 시작에서 `Popen`되고 그때부터 인터프리터 시작과 import(1.75 s [R34])를 치른 뒤 측정을 시작한다. child는 어차피 stdin의 header를 기다리며 막히는 구조인데도 diarization이 끝나기 전에는 만들어지지 않는다. STT 시작 시점은 탐지용 Whisper load(1.99 s)와 겹친다. → `Child`를 `spawn()`(Popen만)과 `send(stage, ctx)`(header와 오디오)로 나눈다. runner는 ingest 직후 `duration_sec >= CHILD_MIN_SEC`이고 VQP-01의 조건이 맞으면 spawn한다. `main()`은 argv로 받은 stage 모듈과 config, schema, base를 header를 읽기 전에 import한다. STT 시작에서 `child_worth`가 참이면 send하고 아니면 `close()`한다.
- **효과와 무손실 근거**: GPU 모드에서 child는 STT 시작 뒤 약 3.6 s에 끝나고 STT는 53 s라 wall 이득은 0이다. 기대할 수 있는 것은 R34의 leftover(child가 도는 동안 stt +0.14 s meeting, +0.51 s mix_de)의 일부인 0-0.3 s뿐이고 측정된 적이 없다. LCP-02를 넣으면 model-free에서는 child가 없어 'prosody가 critical path인 실행'의 이득도 사라진다. (측정 필요) / child가 받는 header, 오디오, 실행 코드가 같고 프로세스 생성 시점만 다르다.
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 가능 · 판정 가드 조건부 유지. child가 STT 시작에서 Popen되고 stdin에서 막히는 구조라는 사실은 맞다. 이득 주장은 근거가 없다: R9, R10(같은 프로세스의 warm import)과 달리 다른 프로세스지만 front는 MSI가 열로 1477-1732 MHz까지 내려가는 구간이고 CPU-only front에서는 VAD worker 4개, pyannote와 코어를 다툰다. 손실 시나리오: diarization이 비거나 실패하면 1.75 s의 CPU와 108 MB를 버리고, front 내내 +108 MB가 붙는다(VQP-02가 없으면 STT 끝까지). 가드: duration >= CHILD_MIN_SEC이고 LCP-02 조건이 참일 때만 spawn하고, 미리 하는 import는 stage가 스스로 하는 것만으로 하며, send 없이 close하는 경로와 argv 프로토콜을 테스트한다. MSI fresh CLI A/B에서 front가 느려지지 않고 STT 첫 load가 빨라질 때만 채택하며, 차이가 없으면 버린다.

#### LXS-10 · prosody가 화자마다 같은 마스크를 두 번 만들고 화자와 무관한 마스크를 S번 다시 만든다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/prosody.py:175-178; src/audioanalizer/pipeline/stages/prosody.py:259; src/audioanalizer/pipeline/stages/prosody.py:278; src/audioanalizer/pipeline/stages/prosody.py:305`
- **내용**: `vmask = mask & tr.voiced & np.isfinite(tr.f0_hz)`를 `_voice`(259)와 `_affect`(305)가 화자마다 각각 계산한다. `np.isfinite(tr.f0_hz)`와 `dsp.is_digital_silence(tr.intensity_db)`(278)는 화자와 무관한 전체 파일 연산인데 화자 수만큼 반복된다. 각각 O(F)(F = 100·T)이고 런당 약 5S회다. → `_Tracks`에 `voiced_finite = tr.voiced & np.isfinite(tr.f0_hz)`와 `silent = dsp.is_digital_silence(tr.intensity_db)`를 한 번 계산해 두고, 175-178 루프에서 화자별 `vmask = mask & tr.voiced_finite`를 한 번 만들어 `_voice`와 `_affect`에 넘긴다.
- **효과와 무손실 근거**: O(F) 불리언 연산이 약 5S회에서 S + 2회로 줄어든다. 100분(F = 60만)에서도 수 ms라 마이크로 수준이다. (정적 추정) / 불리언 AND는 결합 순서와 무관하게 같은 배열을 주고, 나머지는 같은 값의 재사용이다.

#### VQP-12 · Burg 마지막 단계의 forward / backward 오차 갱신은 읽히지 않는다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/voice_quality.py:554-564`
- **내용**: `_burg_lpc`의 각 단계는 rowdot 3회와 오차 갱신 4회(곱 2, 더하기 2)로 (행 × 약 545) 배열을 7번 지난다. 마지막 단계(k = order - 1)의 `fwd`, `bwd` 갱신(L560-563)은 다음 단계가 없어 쓰이지 않는다. profile 60분에 `_burg_lpc`는 self 3.85 s, 누적 6.1 s다. → L560-563을 `if k + 1 < order:`로 감싼다. `coef` 갱신(L564)은 그대로 둔다.
- **효과와 무손실 근거**: Burg의 70 pass 중 4 pass(5.7 %)가 없어진다. profile 60분에서 약 0.2-0.3 s다. (정적 추정) / 버려지는 값만 계산하지 않는다. `coef`에 들어가는 연산과 순서는 그대로다.

#### VQP-15 · _walk step의 미세 비용: np.argmax와 .max()의 Python wrapper, 작은 임시 배열 3개
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 other · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/voice_quality.py:451-459,503-527`
- **내용**: step마다 `np.argmax(ncc)`(Python wrapper 경유), `abs_x[...].max()`(Python으로 구현된 `_amax` 경유), `np.sqrt(np.maximum(energy, _TINY))`와 나눗셈의 새 배열 3개, closure `period_at` 호출이 든다. profile 60분에 440,593 step이고 numpy argmax wrapper 전체가 누적 1.96 s다. → `ncc.argmax()`, `np.maximum.reduce(abs_x[a:b])`로 바꾼다. `np.maximum(energy, _TINY, out=energy)`, `np.sqrt(energy, out=energy)`, `np.divide(num, energy, out=num)`으로 제자리 계산한다. `period_at`의 본문을 loop에 풀어 쓴다.
- **효과와 무손실 근거**: step당 약 1-2 µs로, profile 60분에서 0.5-0.9 s(`_walk` 14.4 s의 약 5 %)다. 측정 필요. (정적 추정) / 같은 C 루프가 같은 원소에 같은 순서로 돈다. wrapper와 임시 배열만 없어진다.

#### LXS-05 · ctx.f0_track_hz / intensity_track_db는 src에 읽는 곳이 없는데 프레임마다 Python round로 만들고 자식에서 부모로 피클한다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/prosody.py:125-134; src/audioanalizer/pipeline/stages/prosody.py:170-171; src/audioanalizer/pipeline/base.py:132-133; src/audioanalizer/_child_stage.py:173,180,96; src/audioanalizer/pipeline/stages/assemble.py:137-138`
- **내용**: prosody가 `[None if math.isnan(v) else round(float(v), 2) for v in tr.f0_hz]`와 `[round(float(v), 2) for v in tr.intensity_db]`로 프레임 수 F(= 100·T + 1)짜리 Python 리스트 2개를 만든다. `child_writes`에 들어 있어 자식이 피클하고 부모가 `pickle.loads`로 푼다. src의 소비자는 없다. assemble은 `ctx.f0_tracks`와 `ctx.loudness_short_term`만 쓰고 text_metrics는 `syllable_nuclei_sec`만 읽는다. 읽는 것은 tests/test_prosody.py, tests/test_speed_equivalence.py:386, tests/test_child_stage.py뿐이다. → 자식은 반올림 전의 float64 배열 2개(`tr.f0_hz`, `tr.intensity_db`)를 넘기고, Context는 `f0_track_hz` / `intensity_track_db`를 첫 접근 때 현행과 같은 식(`round(float(v), 2)`, NaN → None)으로 리스트를 만들어 보관하는 지연 프로퍼티로 바꾼다. 테스트가 읽으면 같은 리스트를 얻고, 파이프라인 런에서는 리스트가 만들어지지 않는다. `np.round`로 대체하지는 않는다.
- **효과와 무손실 근거**: 런당 `round(float())` 2F회(5분 약 6만 회, 100분 약 120만 회)와 부모 쪽 리스트 unpickle이 없어지고, 부모가 끝까지 들고 있는 float 객체 2F개 대신 배열 16 B × F가 남는다. quick meeting은 수십 ms 이하로 추정하며 대부분 자식 CPU다. 정확한 값은 측정 필요다. (정적 추정) / 출력 JSON에 들어가지 않는 필드다. 읽는 쪽이 있으면 같은 원소에 같은 Python `round`를 적용하므로 리스트가 같다.

#### VQP-11 · _periodicity의 중복: frame 3중 gather, pitch용 is_peak 재계산, 누적 에너지의 fancy index 복사
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/voice_quality.py:241-255,278-280,310-316,320,328`
- **내용**: (a) `sliding_window_view(x, width)[starts]`가 fancy index로 전체 frame을 복사하고, `frames[active]`와 `frames[active, :span]`가 같은 행을 두 번 더 복사하며, `np.abs(frames[:, :span])`가 같은 크기의 임시를 만든다. (b) `_best_local_max`가 같은 `ncc`에 두 번 불리는데 pitch 호출(lag 32..267)의 `is_peak`, `peaks`는 harmonicity 호출(lag 2..267)의 30번째 열 이후와 같은 비교다. (c) `_ncc`의 `sq[:, taus + n_win]`, `sq[:, taus]`는 arange fancy index라 복사 2벌이다. profile 60분에 `_periodicity` self 1.25 s, `_best_local_max` 누적 1.33 s, `_ncc` self 1.78 s다. → (a) `view = sliding_window_view(x, width)[::hop][:n_frames]`(복사 없는 view)에서 q를 구하고 `g = view[active]`로 한 번만 gather해 `seg = g - g[:, :span].mean(axis=1, keepdims=True)`로 만든다. (b) `_best_local_max`를 `is_peak`, `peaks` 계산과 선택으로 나눠 pitch 쪽은 `[:, lag_min - 2:]` slice를 재사용한다. (c) `sq[:, n_win:n_win + n_lags] - sq[:, :n_lags]` slice로 바꾼다.
- **효과와 무손실 근거**: frame gather가 3회에서 1회로, 비교와 where가 절반으로 줄고 fancy 복사 2벌이 없어진다. profile 60분에서 약 1 s(prosody의 2 %)로 추정하고, 30 s block에서 임시가 약 40 MB 준다. (정적 추정) / 선택되는 원소와 연산이 같다. 행 평균은 두 경우 모두 행 안에서 연속한 span개 원소를 더하므로 같은 값이 기대되고 테스트로 증명한다. (b), (c)는 같은 원소의 view 재사용이다.

#### VQP-13 · prosody 출력 조립의 원소별 Python: frame마다 round()로 만드는 track list와 bin마다 np.median을 부르는 f0 timeline
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 vectorization · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/prosody.py:170-172,445-449`
- **내용**: `ctx.f0_track_hz`, `ctx.intensity_track_db`를 원소마다 `round(float(v), 2)`로 만든다. frame이 10 ms여서 60분에 약 70만 번의 Python `round`가 든다(profile의 builtins.round 212만 회 중 약 70만 회, 약 0.55 s; 나머지는 `_walk`). `_f0_timeline`은 화자의 bin(1 s)마다 `np.median`을 부른다(60분 합계 최대 약 3,600회). → track은 `y = arr * 100.0; cand = np.rint(y) / 100.0` 뒤 `.tolist()`로 만든다. `abs(y) >= 2**30`이거나 소수부가 0.5에서 1e-6 안쪽인 원소(동률 근처)만 기존 `round(float(v), 2)`로 다시 계산한다. f0의 NaN 자리는 object 배열에 None을 넣어 list로 바꾼다. f0 timeline은 `np.lexsort((f0, bins))`로 bin 안을 정렬해 가운데 원소(짝수면 두 원소의 합 / 2)를 한 번에 고른다.
- **효과와 무손실 근거**: 60분에 약 0.3-0.6 s(분당 5-10 ms)다. quick meeting에서는 0.05 s 미만이다. (로그에서 유도) / 동률에서 1e-6 이상 떨어지고 `|y| < 2**30`인 값은 `rint(fl(100x))`가 정확한 100x의 최근접 정수와 같다. `k / 100`은 IEEE 나눗셈이라 십진수 k/100의 최근접 double이므로 Python `round(x, 2)`와 같다. 가드에 걸린 원소는 기존 경로다. median은 정렬된 가운데 원소 1개 또는 2개의 평균으로 `np.median`과 같은 산술이다(vmask가 유한한 f0만 고른다).

#### VQP-14 · 화자 루프 안에서 다시 계산되는 불변량: overlap_spans() S+1회, 화자 span 2회, vmask 3회, ~overlap과 digital-silence mask
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/prosody.py:159-166,244,259,278,305,442; src/audioanalizer/pipeline/base.py:182-212`
- **내용**: `ctx.overlap_spans()`는 캐시가 없어 호출마다 화자별 union과 이벤트 정렬(O(D log D))을 다시 한다. prosody에서 mask용 1회, `speaker_pieces(spk, exclude_overlap=True)`가 화자마다 1회로 모두 S+1회다. `speaker_spans`의 D 전체 scan과 union은 화자당 2회다. `mask & tr.voiced & np.isfinite(tr.f0_hz)`는 화자마다 `_voice`, `_affect`, `_f0_timeline`에서 3번, `~overlap`과 `dsp.is_digital_silence(tr.intensity_db)`는 화자마다 전체 frame 길이로 다시 계산된다. → `__call__`에서 `overlap_spans()`와 화자별 union span을 한 번 구한다. `_piece_measures`에는 `subtract_spans(spans, overlap)`으로 만든 piece 목록을 넘기고(`speaker_pieces`와 같은 `round(s * sr)`, `b > a` 규칙), mask에도 같은 span을 쓴다. `tr.voiced & np.isfinite(tr.f0_hz)`, `~overlap`, digital-silence mask는 루프 밖에서 한 번, `vmask`는 화자당 한 번 만들어 세 함수에 넘긴다.
- **효과와 무손실 근거**: O((S+1)·D log D + 2·S·D)가 O(D log D + S·D)로 줄고 전체 frame pass가 화자당 약 10회 준다. 100분, 8화자에서 0.05-0.1 s 수준으로 추정한다. (정적 추정) / 같은 함수의 같은 입력에 대한 결과를 재사용한다. diar_segments는 stage 동안 바뀌지 않는다.

#### VQP-16 · block마다 다시 만드는 것들: resample_poly의 FIR 설계, Gaussian 창, _peak의 float64 임시와 중복 평균 제거
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 caching · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/voice_quality.py:115-118,127-128,165-169,534-539,597-610`
- **내용**: (a) `signal.resample_poly(x, 11, 16)`은 호출마다 같은 321 tap Kaiser FIR를 다시 설계한다. (b) `_gaussian_window(n_win)`을 block마다 다시 계산한다. (c) `_peak`가 block마다 float64 변환, `x - mean`, `abs` 임시를 만들고, 이어지는 loop가 같은 변환과 평균 제거를 다시 한다. profile 60분에 block은 717개다. → (a) (up, down)별로 scipy 기본과 같은 인자의 `firwin`으로 한 번 설계해 `window=` 계수 배열로 넘긴다. (b) n_win별로 창을 캐시한다. (c) peak를 `np.maximum(x.max() - m, m - x.min())`(m은 지금과 같은 float64 평균)으로 구해 `x - mean`, `abs` 임시 2벌을 없앤다.
- **효과와 무손실 근거**: block당 약 0.3-0.5 ms와 block 크기 임시 2벌이 준다. profile 60분에서 0.3-0.4 s 수준이다. (정적 추정) / (a) 같은 scipy 함수와 같은 인자로 만든 계수다. (b) 같은 값을 재사용한다. (c) fl(a - m)이 a에 대해 단조이므로 max|x_i - m|은 max(fl(xmax - m), fl(m - xmin))과 같고, NaN과 inf는 `np.maximum`이 그대로 전파한다.

### 6.10.5 조건부 후보 (E3: 출력이 바뀔 수 있어 A/B 규칙으로 동등 이상이 증명될 때만)

#### VQP-05 · [E3 주의] _walk를 run과 방향을 가로질러 lockstep으로 벡터화한다(bit 동일 불가, 가드와 스칼라 fallback 필요)
- **등급**: 영향 C · 정확성 E3 · 공수 L · 우선순위 X · 분류 vectorization · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/voice_quality.py:430-480,483-528`
- **현재 동작**: `_walk`는 mark 하나마다 Python에서 `period_at`, `round` 3회, `np.correlate`(약 0.45 주기 분량의 lag × 한 주기), 누적합 slice 연산 5개, `argmax`, 포물선, slice max를 돈다. profile 60분에 32,364 walk, 440,593 step, 누적 14.4 s(self 6.3 s)로 prosody의 30 %다. 다음 mark가 앞 mark에 의존하므로 한 walk 안에서는 벡터화할 수 없다. `np.correlate`의 분자는 lag마다 BLAS dot이어서 다른 kernel(einsum, matmul, FFT)로 바꾸면 합산 순서가 달라진다.
- **제안**: block 안의 모든 run × 두 방향 walk를 한 step씩 동시에 진행한다. 활성 walk의 template과 후보 창을 패딩한 2-D gather로 모아 분자를 행별 einsum으로 구하고, 에너지는 run별 `cs`에서 gather한다. bit 동일이 아니므로 가드를 둔다. argmax 1, 2위 차, `ncc[j] - 0.3`, `peak - min_peak`, `round()` 인자의 반정수 거리, lo/hi 경계 거리 중 하나라도 1e-9 미만인 step이 나온 walk는 지금의 스칼라 `_walk`로 처음부터 다시 돈다.
- **기대 효과**: GPU 모드 wall 이득은 0이다(child). lockstep은 step마다 walk당 lag x 한 주기(약 60 x 130 = 7,800 원소) gather가 새로 생겨 스칼라 step(profile 33 µs, 실제 약 20 µs)과 비슷한 비용이 되므로 _walk의 60-70 %가 아니라 10-45 %(60분 model-free에서 약 1-4 s) 이하로 보며, 활성 walk가 적은 꼬리 구간에서는 오히려 느려질 수 있다. (분석가 원추정: step당 numpy 호출 약 15회가 동시 walk 수로 나뉜다. run이 짧고 많은 실제 발화에서 `_walk` 14.4 s의 60-70 %(profile 60분에서 약 9-10 s)를 줄일 수 있다고 추정하나 측정 필요.; 근거 유형: 측정 필요)
- **무손실 근거**: 분자의 합산 순서가 바뀌어 mark 위치가 1e-13 sample 수준으로, jitter와 shimmer의 합이 rel 1e-12 수준으로 달라진다. 가드로 argmax, 임계, 반올림 결정의 뒤집힘을 배제해도 최종 5자리 반올림 경계는 확률적으로만 안전하다. 결정이 뒤집힐 수 있으므로 no-loss 규칙상 A/B가 동등 이상을 증명해야만 채택할 수 있다.
- **잃을 수 있는 것**: 출력: jitter_local, shimmer_local이 마지막 자리에서 달라질 이론적 가능성이 있어 A/B와 소유자 승인 없이는 채택할 수 없다. 유지보수: 기준인 스칼라 구현과 lockstep 구현을 함께 유지해야 한다.
- **검증 방법**: 스칼라 `_walk`를 기준으로 EN2002a 전체와 합성 1,000 run에서 mark 차 1e-9 sample 이하, `_PeriodStats` rel 1e-9 이하, 최종 반올림 출력 완전 일치를 확인한다. 시간은 child prosody seconds로 본다.
- **선행 기록**: R137, R136 ('the period walk is Python') (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 과대 · 손실 가능 · 판정 조건부(E3). 현재 동작과 수치(32,364 walk, 440,593 step, 누적 14.4 s, self 6.3 s, prosody의 30 %)는 맞고, np.correlate의 분자가 lag별 dot이라 kernel을 바꾸면 bit가 달라진다는 진단도 맞다. 제안의 가드 목록은 불완전하다: `int(period / 2.0)`의 정수 경계(h가 1 바뀌면 창이 달라진다), add_chain의 `np.round((marks[:-1] + marks[1:]) / 2)`, `ratio <= 1.3`, 주기 floor / ceiling, `factor <= 1.6`, 그리고 prosody.py:289-290의 5자리 반올림 경계가 빠져 있어 지금 형태로는 결정이 뒤집힐 수 있다. jitter와 shimmer에는 WER / DER 같은 A/B 지표가 없으므로 채택 기준은 no-loss 규칙 (1)뿐이다. 위 경계를 모두 가드하고 걸리면 스칼라로 다시 돌아 최종 JSON이 완전히 같음을 보여야 하며, 그래도 VoiceQuality의 반올림 전 값은 `==` 테스트가 불가능하고 구현 두 벌을 유지해야 한다. 권고: VQP-04, VQP-11, VQP-15(모두 E0 / E1)를 먼저 넣고 남은 _walk 시간을 MSI에서 잰 뒤, prototype이 스칼라보다 확실히 빠를 때만 다시 검토한다. 그 전에는 계획의 맨 뒤에 둔다.

### 6.10.6 기각 · 중복



- VQP-01 · 겹칠 작업이 없는 model-free 실행(60 s 이상)이 child 시작 비용을 그대로 떠안는다: child_worth가 겹침 가능성을 보지 않는다 → **LCP-02**에 병합(같은 변경).

## 6.11 오디오 이벤트 · 웃음 검출 · 상호작용 · 주 화자

### 6.11.1 알고리즘 분석

**[EVI] 오디오 이벤트 · 웃음 · 상호작용 · 주 화자**

**EVI: audio_events / laughter / interaction / main_speaker 알고리즘 분석**

**AST 태거 (`audio_events.py` 49-105, 273-321).** `grid`는 cell 수 `ceil(T/hop)`, 창당 cell 수 P=5, 창 수 `n = cells - 4`(약 T/2)를 만든다. `detect`는 창마다 `ctx.audio`의 163,840 샘플 view를 잘라 batch 8로 묶고, `ASTFeatureExtractor`가 clip마다 kaldi fbank(25 ms 프레임, 10 ms shift, 1022 프레임을 0으로 1024까지 채움)를 계산한다. 정규화는 창별이 아니라 고정 상수 `(x - mean) / (2 std)`이고 dither와 CMN이 없다고 가정한다(transformers 4.x 기준 지식, 5.22.2는 테스트로 확인해야 한다). hop 2 s = 32,000 샘플 = 정확히 200 프레임이므로 창 k의 프레임 j는 파일 전체 fbank의 프레임 200k + j와 같은 400 샘플에서 나온다. 즉 오디오 1초가 다섯 번 featurize되고(143창 x 1022 = 146,146 프레임 대 고유 약 29,400), ViT(1214 토큰, 12층)도 다섯 번 encode된다. encoder는 창 전체 self-attention이라 공유할 수 없다. 비용은 O(T/hop x window)이고 GPU에서 창당 15.5 ms(2.22 s / 143, R139), 오디오 1시간당 35-36 s, CPU에서 창당 1.34 s이다(R140). featurization은 0.46-0.53 s이지만 new6 이후 GPU 대기와 겹친다.

**후처리.** `cell_scores`는 cell마다 덮는 창들의 최솟값(O(cells x P), Python 루프), `events_from_cells`는 type별 cell 루프(O(types x cells)), `join_spans`는 정렬 병합이다. 출력에 남는 것은 threshold 이상인 cell의 값뿐이며 cell 표 자체는 출력되지 않는다. 이 성질 때문에 "어느 type에서도 살아 있는 cell을 덮지 않는 창"의 점수는 출력에 영향을 주지 못한다(EVI-01의 근거). event별 화자 귀속은 `speakers_active`가 diar 전체를(O(E x D)), `turn_speaker`가 turn 전체를 두 번(O(E x Tn)) 훑는다. `_count_in_turns`는 O(S x types x E)이다.

**laughter (`laughter.py`, 기본 off).** `to_8k`(polyphase) -> `features`: 2048점 rfft를 186 샘플마다(초당 43 프레임) 4096 프레임 블록으로 계산하고, 블록마다 (4096, 2048) int64 인덱스(67 MB)를 새로 만든다. 그 뒤 파일 전체 (frames, 128) 배열에 dB 변환 임시 배열이 여러 개 생긴다(시간당 각 79 MB). 창은 44 프레임, stride 8, batch 64이고 batch마다 `.cpu()`로 동기화한다. `instances`는 filtfilt 뒤 Python while 루프이다. 전부 O(T)이다.

**interaction (`interaction.py`).** `build_turns`: 화자별 `_Speech`(union_spans, O(D log D)), `_merge_runs`가 화자마다 나머지 화자 전체의 union을 다시 만들어(O(S x D log D), runs와 floor에서 두 번) run을 병합하고, run마다 `_host`(O(S))로 listener contribution을 걸러낸다. `_speech_by_speaker`는 `__call__`(89행)과 `build_turns`(212행)에서 두 번 계산된다. `_attach_segment_ids`는 turn마다 그 화자의 모든 segment를 훑는다: O(합_s Tn_s x N_s), super-linear. `_transcript_counts`는 segment마다 `is_question`, 화자별 bisect로 `latest`(O(S log Tn)), `_host`를 계산하고, `overlaps_with`를 위해 모든 segment를 훑는다: O(N^2). 노트북 프로파일 60분에서 `_overlap` 774,253회, 이 함수가 단계 1.038 s 중 0.877 s이다. `_replies`는 정렬 + bisect 창(준선형), `_interruptions`는 겹치는 뒤 turn만 훑되 쌍마다 `clip`을 다시 만든다. `_transitions`는 O(Tn), `ctx.overlap_spans()`는 O(D log D)이다. `topic_boundaries`는 유사도 O(N x window x bag), depth 루프가 접두 / 접미 max를 매번 다시 구해 O(N^2) numpy 원소 연산이다(상수가 작다).

**main_speaker.** 화자마다 turn 전체와 segment 전체를 훑고(O(S x (Tn + N))), `raw_score`가 화자마다 `weights.model_dump()`를 호출하며, `_centrality`는 S x S `eigh`이다. 60분에서 0.001 s이다.

**비용 집중.** 빠른 회의에서 audio_events는 5.06 s인데 자체 작업은 2.2-2.8 s이고, AST load가 laya preload thread의 GIL 점유 옆에서 2.05 s(단독 0.2 s)가 된다(R143). torch op마다 GIL을 놓았다가 다시 얻어야 하므로 Python 호출 수가 많은 창 루프(batch당 clip 8개의 fbank + forward launch 약 300회)가 그 thread와 겹치면 느려진다(R141: 창만 4.60 s). interaction과 main_speaker는 GPU 회의에서 0.02 s이며 super-linear 항(`overlaps_with`, `_attach_segment_ids`, event 귀속, depth 루프)은 긴 파일에서만 드러난다.

### 6.11.2 후보 요약표

| ID | 제목 | 상태 | 영향 | 정확성 | 공수 | 우선순위 | 기대 효과 |
|---|---|---|---|---|---|---|---|
| EVI-01 | AST 창 가지치기: anchor 창(5개마다 1개)으로 죽은 cell을 확정하고, 살아 있는 cell을 덮는 창만 forward한다 | 채택 후보 | A | E1 | M | P0 | 빠른 회의 상한 약 1.6 s(18 batch x 123 ms 중 최소 5 batch만 실행), 뜨거운 anchor 하나당 1 batch(0.12 s)씩 줄어 13개 이상이면 0이다. 뜨거운 anchor 비율은 측정된 적이 없다(config.py:4… |
| EVI-02 | AST의 load와 forward launch를 laya preload 시작 전에 main thread에서 끝내고, 단계 본체는 GIL 없는 `.cpu()` 대… | 채택 후보 | A | E1 | M | P0 | 상한은 약 1.3 s이다: AST load 2.05 -> 약 0.2 s로 1.8 s를 얻지만, 창 feature 0.46-0.53 s가 GPU와 겹치지 못하고 laya 시작 앞에 직렬로 들어간다. launch가 큐 한도나 Windows의 제출 방식 … |
| LGP-01 | 같은 프로세스의 두 번째 파일부터 AST, Laya, accent ECAPA가 STT 피크 구간 내내 카드에 남는다 | 채택 후보 | A | E0 | M | P0 | 둘째 run의 STT 구간에서 AST 약 172-186 MB(R18; registry 210행의 278 -> 478은 sentiment preload 옆의 값) + accent ECAPA(추정치, 근거 없음)는 내려갈 수 있다. laya는 agent… |
| EVI-04 | `overlaps_with`의 전체 쌍 탐색 O(N^2)을 시작 시각 정렬 + 끝 시각 heap sweep으로 바꾼다 | 채택 후보 | B | E1 | S | P1 | 노트북 60분(N = 993)의 이차 부분은 cProfile 아래 `_overlap` 0.454 s + comprehension 자체 시간 약 0.2 s 이하 = 0.5-0.65 s이고, 프로파일러 배율 1.3-2x를 빼면 실제 약 0.3 s로 본다… |
| EVI-05 | `_attach_segment_ids`가 turn마다 화자의 모든 segment를 훑는다: 화자별 정렬 + bisect로 바꾼다 | 채택 후보(검증 미완) | C | E1 | XS | P2 | 합_s(Tn_s x N_s)을 O(N log N + Tn log N + 결과 수)로 바꾼다. 60분 합성 대화에서 대략 10만-25만 호출(추정)이 사라진다. 실측은 측정 필요(프로파일의 caller 분해). |
| EVI-07 | `topic_boundaries`의 depth 루프가 접두 / 접미 max를 매번 다시 계산한다(O(N^2) 원소 연산): `np.maximum.accumula… | 채택 후보(검증 미완) | C | E1 | XS | P2 | O(N^2)을 O(N)으로 바꾼다. 60분(N 약 1000)에서 수 ms, N = 5000에서 약 30-40 ms(정적 추정). |
| EVI-08 | turn 계층의 중복 계산: `_speech_by_speaker` 2회, 화자별 `others` union 2 x S회, `speech_sec`의 S회 diar… | 채택 후보(검증 미완) | C | E0 | XS | P2 | D = 5000, S = 6 기준으로 정렬 병합 수 회와 S x D 반복이 줄어 수 ms-수십 ms이다(정적 추정). 노트북 60분에서 turn 계층 전체가 약 0.16 s이므로 상한은 그 일부이다. |
| EVI-09 | `Lexicons`가 run마다 세 번 따로 만들어져 JSON과 규칙 표를 각각 다시 읽고 만든다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 측정 필요: JSON 크기와 언어 수에 달려 있다(파일당 ms 단위로 추정). `Lexicons.__init__`과 `_load_raw`의 누적 시간을 run당 세 인스턴스에서 재면 된다. |
| EVI-10 | AST 후처리 미세 최적화: `cell_scores` cell 루프, `events_from_cells` 스칼라 루프, `names.index` 정렬 key, … | 채택 후보(검증 미완) | C | E1 | XS | P2 | 100분(cell 3000, type 7)에서 약 10-20 ms, 5분에서 1 ms 미만(정적 추정). |
| EVI-12 | laughter feature의 `np.fft.rfft` 정밀도가 NumPy 주 버전에 따라 달라진다(pyproject는 numpy>=1.26 허용) | 채택 후보(검증 미완) | C | E1 | XS | P2 | 속도 이득은 주장하지 않는다(float32 경로는 메모리가 절반: 블록당 complex128 67 MB 대 complex64 34 MB). 결정성 개선이다. |
| EVI-13 | main_speaker 미세 정리: 화자마다 `weights.model_dump()`, turn 전체와 segment 전체 재순회 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 화자 10명 이상의 긴 회의에서도 ms 이하이다(코드 정리 수준). |
| EVI-06 | event별 화자 귀속이 diar와 turn 전체를 선형 탐색한다(O(E x (D + 2 Tn))): `detect`에서 한 번 만든 정렬 색인 + bisect… | 채택 후보(검증 미완) | C | E1 | S | P2 | O(E x (D + Tn))을 O((D + Tn) log + E x (log + 겹치는 수))로 바꾼다. laughter를 켠 100분 회의에서 약 1-2 s(Python 반복당 약 0.25 us x 수백만: 정적 추정, 측정 필요). 기본 설정의 … |
| EVI-11 | laughter `features` / `to_8k` / `instances`의 임시 메모리와 Python 루프(detector를 켰을 때만) | 채택 후보(검증 미완) | C | E1 | S | P2 | 시간당 일시 RAM 약 300 MB 감소와 블록당 67 MB 감소, CPU는 시간당 0.1 s 수준이다(정적 추정, laughter가 기본 off라 quick suite에는 영향이 없다). 측정 필요: 켠 상태의 peak RAM. |
| LXS-07 | 화자별 세그먼트·turn 묶음을 단계마다 전체 주사로 다시 만든다: _attach_segment_ids는 화자별 turn × 세그먼트 | 채택 후보(검증 미완) | C | E1 | S | P2 | 화자별 turn × 세그먼트 항과 약 5S회의 N 주사가 없어진다. 60분에서 상한은 0.16 s(프로파일러 포함)이고 실제는 그 일부다. quick meeting은 1 ms 미만으로 추정한다. 측정 필요. |
| LXS-08 | Lexicons 인스턴스가 런당 최대 3개이고 캐시가 인스턴스별이다: 사전 항목·마커를 사용 시점마다 다시 토큰화 | 채택 후보(검증 미완) | C | E0 | S | P2 | 60분에서 `tokenize` 28,957회 가운데 사전 항목 몫과 JSON 재로드 2회가 줄어든다(상한: 프로파일 기준 0.14 s + 로드 시간). 호출처별 분해는 측정 필요다. quick meeting은 10 ms 수준으로 추정한다. |
| EVI-03 | fbank를 창마다 다시 계산하지 않고 파일에서 hop 단위 블록으로 한 번만 계산해 창을 잘라 쓴다(프레임 5배 중복 제거) | 기각 | C | E1 | S | - | wall 절감은 첫 batch의 겹치지 않는 feature 약 0.03 s뿐이다: feature 0.46-0.53 s(143창)는 R139로 이미 GPU forward(batch당 약 123 ms) 뒤에 숨어 있고, CPU-only에서는 창당 1.3… |
| LCP-03 | 한 프로세스에서 `run` 을 두 번 부르면 AST, laya, accent ECAPA 가 CUDA 에 남은 채 다음 파일의 STT peak 를 맞는다 | 중복 | A | E0 | S | - | 한 프로세스의 둘째 run부터 STT 구간의 CUDA 상주분에서 AST 약 172-186 MB(R18) + accent ECAPA + laya(CUDA 크기 측정 기록 없음)가 빠질 수 있으나, 둘째 run의 peak을 잰 기록이 없어 확인 불가이다… |

상태별: 채택 후보 4, 채택 후보(검증 미완) 11, 기각 1, 중복 1 (합계 17)

### 6.11.3 채택 후보 상세 (영향 S · A · B)

#### EVI-01 · AST 창 가지치기: anchor 창(5개마다 1개)으로 죽은 cell을 확정하고, 살아 있는 cell을 덮는 창만 forward한다
- **등급**: 영향 A · 정확성 E1 · 공수 M · 우선순위 P0 · 분류 gpu-inference · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/audio_events.py:211-236,281-301 (고칠 테스트 단언은 tests/test_audio_events.py:117-118, 228-229)`
- **현재 동작**: `detect`는 창 n개(약 T/2) 전부를 batch 8로 forward한다(빠른 회의 143창 = 18 batch, GPU 2.22 s [R139]; CPU 창당 1.34 s [R140]). 그런데 `cell_scores`는 cell 값을 덮는 창들의 min으로 만들고 `events_from_cells`는 `if v < threshold: continue`로 threshold 미만 cell을 버리며, cell 표는 출력되지 않는다. 따라서 어떤 창 하나가 type t에서 threshold 미만이면 그 창의 cell 5개는 t에서 이미 죽었고, 모든 type에서 죽은 cell만 덮는 창의 점수는 출력에 영향이 없다.
- **제안**: (1) anchor 집합 A = {k : k % per_window == 0} + {n-1}을 먼저 평가한다(모든 cell이 anchor 하나에 덮인다). (2) type별로 `dead_t[j]` = 평가된 창 중 j를 덮고 `v < thr_t`인 것이 있음(`events_from_cells`와 같은 스칼라 비교식을 쓴다). (3) 평가되지 않은 창 중 어떤 t에서든 죽지 않은 cell을 하나라도 덮는 창만 2차로 평가하고, 평가하지 않은 창의 점수는 +inf로 채워 `cell_scores`에 넘긴다. (4) batch 구성: 오늘의 마지막 부분 batch(창 n-r..n-1, r = n % batch_size)는 항상 오늘 그대로 한 batch로 돌리고, 나머지는 정확히 8개씩 묶되 모자라면 아직 평가하지 않은 창(결과를 저장해 재사용)이나 중복 창으로 채워 batch 크기를 8로 유지한다. 이렇게 하면 forward 횟수가 오늘보다 많아지지 않는다(서로 다른 창 8개씩 소비하므로 최대 q = (n-r)/8 batch). n이 batch 2개 이하이면 오늘 경로를 그대로 쓴다.
- **기대 효과**: 빠른 회의 상한 약 1.6 s(18 batch x 123 ms 중 최소 5 batch만 실행), 뜨거운 anchor 하나당 1 batch(0.12 s)씩 줄어 13개 이상이면 0이다. 뜨거운 anchor 비율은 측정된 적이 없다(config.py:455의 AMI recall 0.20, VoxPopuli 0건은 드물다는 정황일 뿐). 16창 이하의 짧은 clip은 오늘 경로라 0이고, CPU-only는 143창 192 s에서 수십 초에서 100 s 이상 줄 수 있다. (분석가 원추정: 빠른 회의: 마지막 batch 1 + anchor 28개(4 batch) = 5 batch, 뜨거운 anchor 하나당 이웃 최대 8창(1 batch) 추가이므로 5-9 batch로 추정한다. 2.22 s x (5..9)/18 = 0.6-1.1 s, 즉 1.1-1.6 s 절감이다. 긴 파일은 GPU 35-36 s/h가 event가 드물 때 7-10 s/h가 된다. CPU-only는 143창 192 s가 약 40-70 s가 된다. 실제 파일의 뜨거운 anchor 비율은 측정 필요(저장된 창 점수로 오프라인 계산 가능). EVI-02와 합산되지 않는다(tail의 하한이 laya load가 된다).; 근거 유형: 로그에서 유도)
- **무손실 근거**: 최종적으로 살아 있는 cell은 한 번도 죽은 적이 없으므로 그 cell을 덮는 창이 전부 평가되어 min이 정확하다. 죽은 것으로 확정된 cell은 실제로 threshold 미만 창을 하나 가지므로 오늘도 버려진다. 따라서 event, confidence, 귀속이 같다. 비트 동일성은 '같은 batch 크기에서 한 창의 출력 행이 batch 동료와 slot에 의존하지 않는다'는 성질에 달려 있고, 이것은 테스트로 증명해야 한다.
- **잃을 수 있는 것**: 위 불변성이 fp16 CUDA나 fp32 CPU에서 깨지면 E3가 되므로 채택할 수 없다(대안: anchor를 slot k % 8에 고정하는 배치, gcd(5, 8) = 1이라 연속 anchor 8개가 서로 다른 slot을 채운다). 창 점수가 NaN이면 오늘은 `NaN < thr`가 False라 살아남지만 가지치기는 평가하지 않은 창의 NaN을 볼 수 없다(평가된 점수에 NaN이 있으면 전체 평가로 fallback한다). 전부 뜨거운 파일(음악)은 forward 수가 같고 pass 경계의 sync 1회와 겹치지 못한 featurization 1회(약 0.03 s)가 추가된다. `test_audio_events.py:222`의 `many_calls == 1`, `clip_lengths` 단언은 고쳐야 한다.
- **검증 방법**: (1) 무작위 점수 가짜 tagger로 가지치기 on/off의 `detect` 출력이 같은지 검사한다(type별 threshold, n, r, threshold <= 0 포함; forward 수가 baseline 이하인지도 확인). (2) MSI에서 실제 AST(fp16 CUDA, fp32 CPU)로 실제 오디오 창 16개 이상을 오늘 batch 구성과 순서를 섞고 중복으로 채운 batch 8 구성에서 행별 `np.array_equal`로 비교한다. (3) quick 6종 JSON 동일, audio_events timer와 peak CUDA A/B.
- **선행 기록**: R140(창과 hop을 바꾸면 출력이 바뀐다: 여기서는 창과 hop이 그대로이고 출력에 닿지 않는 창만 생략한다), R143(open lead 16) (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 논리는 코드와 맞다: cell 값은 덮는 창의 min이고, threshold 미만 cell은 버려지며, cell 표는 출력되지 않으므로, 끝까지 살아 있는 cell을 덮는 창은 전부 평가되고 생략된 창은 죽은 cell만 덮는다. forward 수가 오늘 이하라는 계산(8개씩 서로 다른 창 소비)도 맞다. batch 경계를 그대로 두고 batch 단위로 건너뛰는 E0 변형은 불가능하다(batch 8, 창당 cell 5에서 모든 batch가 자기 창만 덮는 cell을 가진다). 따라서 전부가 '같은 batch 크기에서 행 결과가 동료와 slot에 무관하다'는 성질에 걸려 있다. 이 성질은 유한한 테스트로 다른 GPU, driver, CPU BLAS까지 보장되지 않고, 깨지면 E3인데 event에는 A/B 정확도 지표가 없어 채택할 길이 없다. 가드: device별로 테스트가 통과한 구성(CUDA fp16, CPU fp32 따로)에서만 켠다; filler 자리에 같은 창을 두 slot에 넣어 run마다 행 동일성을 공짜로 자기 검사하고 다르면 전체 평가로 돌아간다; NaN 점수가 보이면 fallback한다. 평가하지 않은 창의 NaN은 볼 수 없어, 오늘 NaN confidence event가 나오는 경우에 출력이 달라진다. 전부 뜨거운 파일은 pass 경계의 sync와 겹치지 못한 feature 1회로 약 0.03-0.1 s 느려질 수 있다. 먼저 측정할 것: 실제 창 점수로 뜨거운 anchor 비율, 그리고 slot 불변성.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 없을 것으로 예상(테스트 필요). 독립 추정: n = 143, batch 8이면 오늘은 18 forward(8창 17개 + 7창 1개)에 GPU 2.22 s, 즉 batch당 약 123 ms이다. 가지치기의 최소는 마지막 batch(창 136-142) 1개 + anchor 0, 5, ..., 135의 28개 = 4 batch로 5 forward = 0.62 s이므로 GPU 최대 1.60 s가 준다(생략된 104창의 feature 0.33-0.38 s도 CPU에서 빠진다). 뜨거운 anchor 하나당 이웃 8창 = 1 batch(0.12 s, run 안에서는 약 0.17 s)씩 줄어 13개에서 0이 된다. tail은 laya load(2.6 s)에 GIL로 묶여 있어 stage 5.06 s가 약 3.0 s(AST load 2.05 + 5 batch) 아래로는 내려가지 않고, 그 뒤는 text_metrics의 laya 대기로 옮겨 간다. 따라서 빠른 회의의 실효 이득은 0.5-1.6 s이고(AMI 회의라 웃음이 있어 뜨거운 anchor가 0은 아닐 것이다), 16창 이하 clip(fleurs 3종)은 0, suite 합은 약 1-2.5 s(0.3-0.8 %)이다. CPU-only는 창당 1.34 s x 최대 104창 = 최대 약 139 s이다. 논리(min 규칙, threshold 미만 cell 폐기, cell 표 미출력)는 코드와 맞고, forward 수가 오늘 이하라는 계산도 맞다. 가장 강한 반론은 비트 동일성 전체가 '같은 batch 크기에서 한 행의 결과가 동료와 slot에 무관하다'는 성질에 걸려 있다는 점이다: 지금의 테스트(test_audio_events.py:235-253)는 같은 batch 구성끼리만 비교하고, campaign은 batch를 바꿀 때마다 비트 차이를 봤다(R87, R105, R120: 다만 모두 batch 크기나 padding이 바뀐 경우다). 그래서 각 창을 오늘의 slot(k % 8)에 고정하는 배치를 기본으로 삼아 의존을 '동료의 값'으로만 좁히고, CUDA fp16과 CPU fp32를 따로 검사해 통과한 device에서만 켜며, 같은 창을 두 slot에 넣는 run 내 자기 검사에서 다르면 전체 평가로 돌아가야 한다. 깨지면 E3인데 event에는 A/B 지표가 없으므로 채택할 수 없다. 죽은 cell 판정은 `events_from_cells`와 같은 scalar 비교식이어야 한다: threshold가 float32에서 아래로 반올림되는 값(예 0.7)이면 float32 배열 비교와 float64 scalar 비교가 경계의 한 값에서 갈리므로, 그런 threshold와 경계 점수를 테스트에 넣어야 한다. 남는 손실은 둘이다: 입력의 NaN은 모든 sample이 anchor에 덮이므로 fallback이 잡지만, 평가하지 않은 창에서만 생기는 모델 내부 NaN은 잡지 못해 오늘 나오던 NaN confidence event가 사라진다; 전부 뜨거운 파일(음악)은 pass 경계의 sync와 겹치지 못한 feature 1회로 0.03-0.1 s 느려져 속도 규칙을 엄격히 읽으면 걸린다. EVI-02와는 anchor pass만 미리 launch하는 형태로만 양립하고, 두 이득은 더해지지 않는다.

#### EVI-02 · AST의 load와 forward launch를 laya preload 시작 전에 main thread에서 끝내고, 단계 본체는 GIL 없는 `.cpu()` 대기만 하게 한다
- **등급**: 영향 A · 정확성 E1 · 공수 M · 우선순위 P0 · 분류 concurrency · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/pipeline/stages/audio_events.py:83-101,119-172; src/audioanalizer/pipeline/runner.py:142,203-212,279`
- **현재 동작**: `_LOAD_AT = {"text_metrics": "prosody"}`가 prosody 자리에서 laya preload thread를 시작하고, 0.02 s 뒤 audio_events가 그 옆에서 AST를 load한다: 2.05 s(단독 0.2 s) [R143]. R141(AST를 main에서 먼저 load)은 창 루프가 laya load 옆으로 밀려 창만 4.60 s가 되었다. 창 루프가 batch마다 clip 8개의 fbank와 forward launch 약 300회를 `.cpu()` 사이사이에 수행하고, torch op마다 GIL을 다시 얻어야 하기 때문이다.
- **제안**: `AudioEventsStage.preload`(CUDA이고 backend가 ast일 때만)를 추가하고 `_LOAD_AT`에 `"audio_events": "prosody"`를 넣는다. `_preloads`가 `order` 순서로 돌므로 text_metrics의 preload보다 먼저 main thread에서 실행된다. preload는 (a) `_load`, (b) 큐에 넣을 창들의 feature를 한 번에 만들어 한 번의 `.to(device, dtype)`로 올리고(5분: 143 x 1024 x 128 fp16 = 37.5 MB; 긴 파일은 EVI-03의 fbank를 통째로 올려 GPU에서 창을 자른다), (c) 오늘과 같은 batch들의 forward를 읽지 않고 모두 launch해 GPU 텐서 목록을 보관한다. `__call__`은 같은 오디오 배열 / 설정 키일 때 그 목록을 순서대로 `.cpu()`로 읽기만 하고(대기 중 GIL을 놓는다) 나머지 후처리는 그대로이다. preload가 실패하면 오늘 경로를 쓴다(warning은 본 단계에서만 낸다).
- **기대 효과**: 상한은 약 1.3 s이다: AST load 2.05 -> 약 0.2 s로 1.8 s를 얻지만, 창 feature 0.46-0.53 s가 GPU와 겹치지 못하고 laya 시작 앞에 직렬로 들어간다. launch가 큐 한도나 Windows의 제출 방식 때문에 막히면 preload가 GPU 시간 2.2 s를 main에서 다 쓴 뒤에야 laya load 2.6 s가 시작되어 tail이 약 6.2 s에서 6.6 s로 오히려 늘 수 있다: 범위 -1.3 s .. +0.4 s. (분석가 원추정: 상한 약 1.8 s(AST load 2.05 -> 약 0.2-0.3 s, 창은 GPU 시간 2.2 s만 남고 그 사이 laya load 2.6 s가 방해 없이 진행). tail의 GIL 직렬 합 약 6.2 s(audio_events 5.06 + text_metrics 1.15) 대 이상적 겹침 약 4.1-4.5 s이다. 측정 필요: laya load가 실제로 단독 속도로 도는지, text_metrics의 대기가 얼마나 남는지를 봐야 한다.; 근거 유형: 측정 필요)
- **무손실 근거**: 같은 batch, 같은 입력, 같은 kernel이고 읽는 시점만 바뀐다. feature를 한 번에 올려 GPU에서 자르는 형태는 같은 float32 값을 같은 fp16 반올림으로 바꾸는 것이므로 E1로 테스트한다.
- **잃을 수 있는 것**: pageable 메모리에서의 `.to(cuda)`가 stream을 동기화하면 batch마다 올리는 구현은 큐가 쌓이지 않으므로 feature를 먼저 한 번에 올려야 한다(동작 확인 필요). 큐가 깊어도 중간 activation은 launch 시점에 반환되어 재사용되므로 peak CUDA는 오늘과 같다고 예상하나 측정해야 한다(tail은 2.9 GB 대 run peak 5.16 GB). R141이 본 것처럼 시간이 다른 단계로 옮겨갈 뿐일 수 있다(text_metrics가 laya를 기다리는 시간). 60초 미만(child 없음)에서는 prosody thread 시작이 약 0.3 s 늦어진다. CPU-only와 model-free는 변경이 없다.
- **검증 방법**: preload 경로와 직접 경로의 batch별 확률을 `np.array_equal`로 비교한다(`test_audio_events.py:235` 형식, cpu / cuda). quick 6종 A/B에서 audio_events + text_metrics 합, fresh CLI wall, peak CUDA를 본다. synchronized timer로 AST load와 laya load의 시각을 확인한다.
- **선행 기록**: R141(먼저 load했지만 창의 Python 작업이 laya 옆에 남았다: 여기서는 그 작업을 laya 시작 전에 끝낸다), R142(thread에서 DiCoW 옆 실행과 construction race: 여기서는 main thread, DiCoW 이후), R143, R37 (검증: 기각 이력 있으나 새 각도)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 가능 · 판정 가드 조건부 유지. `_preloads`가 `order` 순으로 돌아 audio_events가 text_metrics보다 먼저 main에서 불린다는 것은 맞다. 'forward launch 약 300회'와 launch 전부가 막힘 없이 큐에 들어간다는 전제는 확인 불가이고, R141과 R142는 둘 다 시간이 옮겨졌을 뿐이었다. 손실 시나리오: (1) 60 s 미만 clip(quick 6종 중 4종)은 prosody thread와 laya 시작이 AST load + feature + launch만큼(약 0.3 s) 늦어진다. (2) 긴 파일은 feature 준비(100분에 약 10 s)와 막힌 launch가 laya 앞에 직렬로 서서 최대 2.6 s 느려지므로 창 수 상한이 필요하다(상한 안에서는 EVI-03 없이 한 번에 올려도 5분에 37.5 MB이다). (3) stage 객체는 run 사이에 공유되므로, 보관한 GPU 텐서를 stage에 두고 오디오 배열의 id로 맞추면 다음 파일의 결과와 섞일 수 있다: ctx에 두고 모든 종료 경로에서 풀어야 한다. (4) load와 launch 시간이 어느 stage 시간에도 잡히지 않는다. 출력 쪽은 같은 batch, 같은 kernel이고 한 번에 올려 자르는 형태만 E1 테스트가 필요하다. AST 구성이 laya thread보다 앞서 dtype 경쟁은 오히려 줄어든다. EVI-01과는 anchor batch만 미리 launch하는 형태로만 양립한다. 먼저 측정할 것: preload의 launch 루프 wall(막히는지), 그리고 audio_events + text_metrics 합과 fresh CLI wall.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 가능. 독립 추정: 오늘은 prosody 시작부터 audio_events 끝까지 5.08 s(AST load 2.05 + 창 루프 약 3.0)이고 text_metrics 1.15 s를 더해 약 6.2 s이다. 제안에서는 laya 시작 전의 main 직렬 구간이 AST load 0.2 + 143창 feature 0.46-0.53 + 올리기와 18 forward launch 0.2-0.45 = 0.9-1.2 s이고, 그 뒤 laya 2.6 s가 단독 속도로 돌면 laya는 3.5-3.8 s에 준비된다(GPU 2.2 s는 그 안에 끝난다). text_metrics의 남은 0.4-1.15 s를 더하면 3.9-4.95 s이므로 이상적인 이득은 1.3-2.3 s이다. 현실적으로는 1.3 s 이하로 보며, launch가 막히거나 laya가 단독 속도로 돌지 않으면 0 이하이다(R141, R142는 둘 다 시간이 옮겨졌을 뿐이었다). 60 s 미만 clip은 0에서 -0.3 s이고, 긴 파일도 숨길 수 있는 것은 laya load 2.6 s뿐이라 절대 이득은 늘지 않는다. `_preloads`가 `order` 순으로 돌아 audio_events의 preload가 laya thread보다 먼저 main에서 끝난다는 것은 runner.py:203-212와 stages/__init__.py에서 확인했다. GIL 없이 GPU만 도는 구간을 laya load와 겹친다는 각도는 R141, R142와 다르다. 가장 강한 반론은 짧은 clip이다: tail의 임계 경로가 이미 laya load이고 오늘은 AST load가 그 안에 숨어 있으므로, laya 시작을 약 0.3 s 늦추면 quick 6종 중 4종이 같거나 느려진다. 따라서 창 수 하한(측정으로 정한다, 약 2분 이상)으로 gate해 짧은 파일은 오늘 경로를 그대로 타게 해야 한다. 긴 파일에서 모든 창의 feature를 먼저 만들면 100분에 약 10 s의 직렬 구간과 host RAM 1.57 GB, CUDA 0.79 GB가 들므로, 미리 launch하는 양을 laya load를 덮는 약 20 batch로 막고 나머지는 오늘의 루프로 돌려야 한다. 큐가 막히지 않는다는 전제는 확인 불가이다: pageable `.to(cuda)`가 stream을 동기화한다는 점과 Windows WDDM에서 수천 launch가 막힘 없이 쌓이는지는 launch 루프의 wall로 재야 한다. stage 객체가 run 사이에 공유되므로 보관한 텐서는 오디오 배열의 참조를 쥐고 `is`로 맞추며(id는 재사용된다) 모든 종료 경로에서 풀어야 한다; preload가 OOM으로 중단되면 큐에 넣은 것을 버리고 오늘 경로로 가야 한다. 한 번에 올려 GPU에서 자르는 형태는 E0이 아니라 E1이므로 batch별 `np.array_equal` 테스트가 필요하다. preload 시간이 어느 stage 시간에도 잡히지 않으므로 A/B는 fresh CLI wall과 audio_events + text_metrics 합으로만 판정한다.

#### LGP-01 · 같은 프로세스의 두 번째 파일부터 AST, Laya, accent ECAPA가 STT 피크 구간 내내 카드에 남는다
- **등급**: 영향 A · 정확성 E0 · 공수 M · 우선순위 P0 · 분류 memory-vram · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/audio_events.py:113-117,165-172; src/audioanalizer/text/sentiment.py:49,211-233; src/audioanalizer/pipeline/stages/text_metrics.py:346-350,467-477; src/audioanalizer/pipeline/stages/__init__.py:20-32; src/audioanalizer/pipeline/runner.py:62-76,253`
- **현재 동작**: stage 객체는 `DEFAULT_STAGES`의 인스턴스라 run() 사이에 재사용된다(runner.py:253). AST tagger(`self._tagger`), Laya agent(모듈 전역 `_AGENTS`), accent classifier(`_accent_cache`)는 한 번 로드되면 해제되지 않는다. 따라서 한 프로세스에서 두 번째 파일을 돌리면 Granite 구간(첫 파일 피크 4836 MB)에 AST 약 200 MB(registry 3.5: reserved 278 -> 478)와 Laya, accent ECAPA가 더해진다. quick suite의 피크 수치는 파일당 첫 run 기준으로 보이며, 이 증가를 잰 기록은 registry에 없다.
- **제안**: Stage에 선택적 `park(ctx)` 훅을 두고 runner가 `_FREEZE_BEFORE`("stt") 단계 직전에 모든 stage의 park를 부른다. AudioEventsStage는 `self._tagger.model.to("cpu")`, TextMetrics는 accent classifier의 `mods.to("cpu")`를 하고, 각 `_load`가 사용 직전에 원래 device로 되돌린다. Laya는 agent가 torch 모듈을 노출하는지 확인한 뒤 같은 방식으로 하고, 노출하지 않으면 그대로 둔다. 첫 파일처럼 아직 로드 전이면 아무 일도 하지 않는다. 채택은 두 번째 run의 피크가 규칙(+5 %)을 넘거나 spill이 확인될 때로 한정한다.
- **기대 효과**: 둘째 run의 STT 구간에서 AST 약 172-186 MB(R18; registry 210행의 278 -> 478은 sentiment preload 옆의 값) + accent ECAPA(추정치, 근거 없음)는 내려갈 수 있다. laya는 agent가 torch 모듈을 내놓는지와 CUDA 크기가 확인 불가라 합계 300 MB 이상(S)은 증명되지 않았고, 단일 파일 CLI에서는 0이다. (분석가 원추정: 두 번째 파일부터 피크 CUDA가 최소 200 MB(AST) + accent ECAPA(약 80 MB 추정) + Laya 크기(측정 필요)만큼 내려간다. 4836 MB에 300-800 MB가 더해지면 6 GB 카드의 shared-memory spill 경계다.; 근거 유형: 로그에서 유도)
- **무손실 근거**: `.to()` 왕복은 가중치 값을 그대로 복사하고 forward의 kernel과 shape는 같다. 출력에 관여하는 연산 순서는 바뀌지 않는다.
- **잃을 수 있는 것**: 다파일 프로세스에서 파일당 수백 MB의 host<->device 왕복 시간(0.1-0.4 s 추정, 측정 필요)과 그만큼의 host RAM이 든다. spill이 없는 환경에서는 느려지기만 하므로 측정 뒤 조건부로 켜야 한다. 단일 파일 CLI는 변화가 없다.
- **검증 방법**: 한 프로세스에서 quick meeting을 두 번 돌려 두 번째 run의 STT 시작 시점 `torch.cuda.memory_allocated()`와 피크를 park 유무로 비교한다. park 왕복 뒤 모든 parameter의 sha256 동일 테스트와 출력 JSON 동일성 테스트를 둔다.
- **선행 기록**: 없음 (R42는 run_asr 경로의 차이만 기록) (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 가능 · 판정 가드 조건부 유지. 상주 사실과 인스턴스 공유는 확인했다. 'quick suite의 peak이 파일당 첫 run 기준'이라는 전제는 확인 불가이고, registry 62행(한 프로세스 안에서 run당 16-25 MB drift)은 오히려 반복 run 측정이 있었음을 시사하므로 둘째 run의 STT 시작 시점 `memory_allocated`를 먼저 재야 한다. 손실 시나리오: (1) park한 가중치만큼 host RAM이 STT 구간(peak RAM 구간)에 더해져, laya까지 옮기면 +10 % 규칙을 넘을 수 있다. (2) spill이 없는 다중 run에서는 파일마다 왕복 시간만큼 느려진다(laya의 `.to(cuda)`만 0.35 s, R146). (3) `_from_pretrained`(device_map 경로)로 올린 AST가 `.to()` 왕복을 허용하는지 테스트가 필요하다. (4) park가 중간에 실패하면 모듈이 반쯤 옮겨진 채 남아 다음 사용이 STAGE_FAILED가 되므로, 예외 시 모델을 버리고 다시 load해야 한다. 가드: 측정된 초과나 spill에서만 켜고, parameter sha256 동일 + 둘째 run JSON이 새 프로세스와 같은지 검사한다. 별개로 발견한 점: `TextMetrics._accent_calibrated`(text_metrics.py:350, 384)가 run 사이에 지워지지 않아, 둘째 파일에서 `_accent`가 일찍 반환되는 같은 id의 화자에게 앞 파일의 값이 쓰인다. 다중 run 출력 비교에서 이것이 먼저 드러날 수 있으니 따로 다뤄야 한다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 가드 조건부 허용 · 손실 가능. 독립 추정: AST는 약 86.6M parameter x 2 byte(fp16) = 약 173 MB이다(registry R143의 0.17 GB와 맞는다). laya는 내려받은 모델이 647 MB(registry 72행)이므로 fp32로 카드에 있다면 약 0.6 GB이고 `.to(cuda)` 0.35 s와도 맞지만, agent가 torch 모듈을 내놓는지는 확인 불가이다. accent ECAPA는 약 80-90 MB(추정, accent 대상 화자가 있을 때만)이다. 합계 최대 약 0.9 GB가 둘째 run의 STT 구간에서 내려갈 수 있다. 단 CLI는 프로세스당 파일 하나(cli.py:53 `run(input, cfg)`)라 제품 경로의 이득은 0이고, 켜면 파일당 왕복 시간이 약 0.2 s(AST만)에서 약 1.0 s(laya 포함: 내리기 0.3-0.6 + 올리기 0.35)까지 늘어난다. 가장 강한 반론은 전제가 측정된 적이 없다는 점이다. 4836 MB에 약 0.9 GB가 더해졌다면 6 GB 카드에서 이미 spill이 보였어야 하므로, quick suite가 항목마다 새 프로세스였는지(그러면 문제가 실재한다) 한 프로세스였는지(그러면 peak에 이미 들어 있다)를 먼저 확인해야 하는데, 저장소에는 peak을 재는 코드가 없어 확인 불가이다. 손실 시나리오는 넷이다: (1) spill이 없는 다중 run은 파일마다 0.2-1.0 s 느려진다; (2) laya까지 내리면 STT 구간의 host RAM이 약 0.65 GB 늘어 +10 % 규칙을 넘는다(fleurs_ko 2263 MB 기준 +29 %); (3) `.to("cpu")`는 block을 PyTorch cache에 남기므로 `empty_cache()`(회당 약 0.15 s)를 하지 않으면 reserved가 줄지 않고, spill은 allocated가 아니라 reserved에 달려 있는데 registry의 peak은 allocated 기준이다; (4) park가 중간에 실패하면 모듈이 두 device에 걸쳐 다음 forward가 STAGE_FAILED가 된다. `_from_pretrained`는 CUDA에서 `device_map=device`로 올리므로(stt_models.py:147) transformers 5.22.2에서 `.to()` 왕복이 허용되는지는 MSI에서 확인해야 한다(단일 device라 hook이 없을 것으로 보지만 확신하지 못한다). 가드: 기본은 끄고 STT 시작 시점의 여유 메모리가 측정된 기준 아래일 때만 켠다; AST와 accent ECAPA부터 하고 laya는 RAM 측정 뒤에 정한다; 실패하면 모델을 버리고 다시 load한다; 왕복 뒤 state_dict sha256과 둘째 run JSON이 새 프로세스의 것과 같은지 검사한다. `_accent_calibrated`가 run 사이에 남는 문제(text_metrics.py:350, 384, 435)는 코드에서 확인했고, 다중 run 출력 비교에서 먼저 드러나므로 따로 고쳐야 한다.
- **동일 제안(병합됨)**: LCP-03

#### EVI-04 · `overlaps_with`의 전체 쌍 탐색 O(N^2)을 시작 시각 정렬 + 끝 시각 heap sweep으로 바꾼다
- **등급**: 영향 B · 정확성 E1 · 공수 S · 우선순위 P1 · 분류 algorithmic-complexity · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/pipeline/stages/interaction.py:413-419; src/audioanalizer/pipeline/stages/interaction.py:532-533`
- **현재 동작**: `_transcript_counts`가 segment i마다 `for j, o in enumerate(segs)` 전체를 돌며 `_overlap(...) > 0`을 검사한다: 화자가 다른 쌍마다 1회, O(N^2). 노트북 프로파일 60분에서 `_overlap` 774,253회(오디오 3배에 호출 약 9배), `_transcript_counts` 0.877 s로 단계 1.038 s의 대부분이다. 그중 `is_question`이 최대 0.283 s이다.
- **제안**: 루프 앞에서 한 번 계산한다: `order = sorted(range(N), key=lambda i: (segs[i].start_sec, i))`, `out = [[] for _ in range(N)]`, `heap = []`. order의 i마다: `end > start`가 아니면 건너뛴다(길이 0 이하 segment는 오늘도 겹침이 없다). `while heap and heap[0][0] <= start_i: heappop`. heap의 모든 (e_j, j)에 대해 `segs[j].speaker_id != segs[i].speaker_id`이면 `out[i].append(j); out[j].append(i)`. 그 뒤 `heappush(heap, (end_i, i))`. 본 루프에서는 `flags["overlaps_with"] = sorted(out[i])`를 넣는다. 정렬 순서는 `_replies`의 `order`와 공유할 수 있다.
- **기대 효과**: 노트북 60분(N = 993)의 이차 부분은 cProfile 아래 `_overlap` 0.454 s + comprehension 자체 시간 약 0.2 s 이하 = 0.5-0.65 s이고, 프로파일러 배율 1.3-2x를 빼면 실제 약 0.3 s로 본다. N^2으로 늘어 100분 약 0.8 s, 3시간 약 2.7 s가 되고, MSI 빠른 회의는 단계 전체가 0.02 s라 0이다. (분석가 원추정: O(N^2)을 O(N log N + 겹치는 쌍 수)로 바꾼다. 노트북 60분에서 이차 부분은 약 0.4-0.6 s(프로파일러 포함)이고 100분에서는 약 2.8배이다. MSI 빠른 회의는 0.02 s라 이득이 없다. DiCoW로 짧은 segment가 많은 실제 긴 회의의 N은 측정 필요.; 근거 유형: 로그 실측)
- **무손실 근거**: `max(0, min(e_i, e_j) - max(s_i, s_j)) > 0`은 s_j < e_i, s_i < e_j, e_i > s_i, e_j > s_j와 동치이다(IEEE에서 a - b > 0은 a > b와 같다). sweep은 s_j <= s_i이고 e_j > s_i인 양의 길이 j만 active로 두므로 같은 쌍 집합을 만들고, `sorted`가 오늘의 j 오름차순을 복원한다. 화자 비교식(None 포함)은 그대로이다.
- **잃을 수 있는 것**: 없음에 가깝다: 한 segment가 다른 모든 segment와 겹치는 병적인 경우에도 출력 크기에 비례한다. 시간이 NaN인 segment는 오늘도 정의되지 않는다.
- **검증 방법**: 무작위 segment(동일 시작, 길이 0과 음수, 화자 None, 정렬되지 않은 입력)로 옛 list comprehension과 새 결과가 같은지 `tests/test_speed_equivalence.py` 형식으로 검사한다. 노트북 프로파일 60분에서 `_overlap` 호출 수를 다시 본다.
- **선행 기록**: R138(추진하지 않음: 100분 회의에서도 단계가 1 s 미만. 그 이유는 GPU 회의에서 여전히 유효하므로 등급은 B이고, 여기서는 요청된 정확한 수정안을 제시한다) (검증: 기각 이력 있으나 새 각도)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 코드와 프로파일 수치(60분에 774,253회, `_transcript_counts` 0.877 / 1.038 s, `is_question` 0.283 s)가 맞다. 동치성도 확인했다: 유한한 시각에서 `_overlap > 0`은 min(e_i, e_j) > max(s_i, s_j)와 같고, sweep은 s_j <= s_i이고 e_j > s_i인 양의 길이 j만 heap에 남기며(top만 pop해도 end <= start_i인 것이 모두 빠진다), 같은 시작 시각 쌍과 길이 0 이하, 화자 None, +inf 끝 시각도 오늘과 같은 집합을 주고 `sorted`가 j 오름차순을 되돌린다. 유일한 차이는 NaN 시각이다(오늘도 min / max 순서에 따라 정의되지 않는다): NaN이 하나라도 있으면 옛 경로로 가는 가드를 둔다. R138의 이유(100분에서도 단계 1 s 미만)는 100분까지는 여전히 유효해 등급은 B이다. 새 각도는 호출 수가 오디오 3배에 9배라는 프로파일과 3시간 파일에서의 증가이다. 테스트: 무작위 segment(동일 시작, 길이 0과 음수, None, 정렬 안 된 입력, inf)에서 옛 comprehension과 list 동일성을 검사한다.

### 6.11.4 채택 후보 (영향 C: 미세 최적화 · 코드 건강)

#### EVI-05 · `_attach_segment_ids`가 turn마다 화자의 모든 segment를 훑는다: 화자별 정렬 + bisect로 바꾼다
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 algorithmic-complexity · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/interaction.py:283-293`
- **내용**: turn t마다 `by_spk[t.speaker_id]` 전체에 `_overlap(...) > 0`을 적용한다: 호출 수 = 합_s(Tn_s x N_s)로 turn 수와 segment 수가 함께 늘어 이차이다. 노트북 프로파일의 `_overlap` 774,253회 중 `_transcript_counts` 밖의 몫이 여기서 나온다(분리된 수치는 없다). → 화자별로 인덱스를 `(start_sec, i)`로 정렬하고 `starts`와 끝 시각의 접두 최댓값 `pmax`를 만든다. turn마다 `hi = bisect_left(starts, t.end_sec)`(s < t1 필요), `lo = bisect_right(pmax, t.start_sec)`(그 앞은 모두 e <= t0)를 구하고 `t.segment_ids = sorted(i for i in idx[lo:hi] if _overlap(...) > 0)`으로 둔다. 같은 술어를 상위집합에 적용한다.
- **효과와 무손실 근거**: 합_s(Tn_s x N_s)을 O(N log N + Tn log N + 결과 수)로 바꾼다. 60분 합성 대화에서 대략 10만-25만 호출(추정)이 사라진다. 실측은 측정 필요(프로파일의 caller 분해). (정적 추정) / 겹침 > 0의 필요조건(s < t1, e > t0)으로 후보를 줄인 뒤 원래 술어를 그대로 적용하고 인덱스 오름차순으로 정렬하므로 목록이 같다.

#### EVI-07 · `topic_boundaries`의 depth 루프가 접두 / 접미 max를 매번 다시 계산한다(O(N^2) 원소 연산): `np.maximum.accumulate`로 바꾼다
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 algorithmic-complexity · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/interaction.py:494-499`
- **내용**: `for i in range(len(sims_arr))`에서 `sims_arr[: i + 1].max()`와 `sims_arr[i:].max()`를 호출한다: numpy 호출 2N회, 원소 비교 합계 N^2이다. N = 3000이면 약 900만 원소에 6000 호출(수십 ms)이다. → `l = np.maximum.accumulate(sims_arr)`, `r = np.maximum.accumulate(sims_arr[::-1])[::-1]`, `depth = (l - sims_arr) + (r - sims_arr)`로 바꾼다(연산과 순서가 원소마다 같다).
- **효과와 무손실 근거**: O(N^2)을 O(N)으로 바꾼다. 60분(N 약 1000)에서 수 ms, N = 5000에서 약 30-40 ms(정적 추정). (정적 추정) / max는 순서와 무관하게 정확하고(sims는 유한값), depth의 두 뺄셈과 덧셈은 같은 float64 연산을 같은 순서로 한다.

#### EVI-08 · turn 계층의 중복 계산: `_speech_by_speaker` 2회, 화자별 `others` union 2 x S회, `speech_sec`의 S회 diar 순회, 쌍마다 `clip` 재계산
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/interaction.py:89; src/audioanalizer/pipeline/stages/interaction.py:212; src/audioanalizer/pipeline/stages/interaction.py:243-245; src/audioanalizer/pipeline/stages/interaction.py:133-137; src/audioanalizer/pipeline/stages/interaction.py:334-337`
- **내용**: `__call__`과 `build_turns`가 같은 diar로 `_speech_by_speaker`를 각각 만든다. `_merge_runs`는 화자마다 다른 화자들의 span 전체를 다시 정렬 병합한다(runs와 floor에서 총 2S번, 각 O(D log D)). `speech_sec`은 화자마다 diar 전체를 돈다(O(S x D)). `_interruptions`는 (a, b) 쌍마다 `speech[a].clip(...)`을 새로 만든다. → `build_turns(diar, ..., speech=None)`에 선택 인자를 추가해 `__call__`의 `speech`를 넘긴다. `speech_sec`은 diar를 한 번 돌며 화자별로 같은 순서로 누적한다(`0 + x` 시작과 덧셈 순서 유지). `_interruptions`는 turn a의 clip을 바깥 루프에서 한 번(지연 계산), b의 clip은 turn 인덱스 key의 dict에 memo한다. `others`는 구조를 유지하되 측정으로 필요가 확인될 때만 다른 union으로 바꾼다.
- **효과와 무손실 근거**: D = 5000, S = 6 기준으로 정렬 병합 수 회와 S x D 반복이 줄어 수 ms-수십 ms이다(정적 추정). 노트북 60분에서 turn 계층 전체가 약 0.16 s이므로 상한은 그 일부이다. (정적 추정) / 같은 입력에서 결정적으로 나온 동일한 값을 재사용하는 것이고, 화자별 합은 같은 원소를 같은 순서로 더한다.

#### EVI-09 · `Lexicons`가 run마다 세 번 따로 만들어져 JSON과 규칙 표를 각각 다시 읽고 만든다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 caching · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/interaction.py:382; src/audioanalizer/pipeline/stages/text_metrics.py:368; src/audioanalizer/pipeline/stages/stt.py:1262; src/audioanalizer/text/lexicons.py:127-151`
- **내용**: `Lexicons(ctx.config.data_dir)`가 stt, interaction, text_metrics에서 각각 생성된다. `_raw`(JSON 파싱)와 `_cache`(언어별 질문 규칙, backchannel key, phrase 표)가 인스턴스 단위라 같은 파일을 최대 세 번 읽고 같은 표를 세 번 만든다. → `text/lexicons.py`에 `shared(data_dir)` 팩토리를 둔다: key = (resolve한 경로, lexicons/*.json의 (이름, st_mtime_ns, st_size) 튜플)인 모듈 dict로 인스턴스를 재사용하고 세 호출 지점이 이를 쓴다. 같은 프로세스의 다음 run(bench, run_asr)에서도 재사용된다.
- **효과와 무손실 근거**: 측정 필요: JSON 크기와 언어 수에 달려 있다(파일당 ms 단위로 추정). `Lexicons.__init__`과 `_load_raw`의 누적 시간을 run당 세 인스턴스에서 재면 된다. (측정 필요) / 표는 파일 내용의 결정적 함수이고 key가 파일 stat을 포함하므로 동일한 값을 재사용하는 것이다.

#### EVI-10 · AST 후처리 미세 최적화: `cell_scores` cell 루프, `events_from_cells` 스칼라 루프, `names.index` 정렬 key, type별 / 화자별 event 재순회
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 vectorization · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/audio_events.py:211-219; src/audioanalizer/pipeline/stages/audio_events.py:222-236; src/audioanalizer/pipeline/stages/audio_events.py:313-320; src/audioanalizer/pipeline/stages/audio_events.py:324-330`
- **내용**: `cell_scores`는 cell마다 numpy `min` 호출(T/2회), `events_from_cells`는 type 7개 x cell마다 np.float32 스칼라 비교, 정렬 key는 event마다 `names.index`를 쓴다. `count_by_type`, `total_sec_by_type`, `_count_in_turns`는 (type, 화자) 조합마다 event 전체를 다시 돈다. → `cell_scores`: +inf로 P-1행씩 덧댄 배열의 P개 shift view에 `np.minimum.reduce`를 적용한다. `events_from_cells`: `np.flatnonzero(~(scores < threshold))`로 살아 있는 cell만 Python 루프에 넣는다(병합 로직은 그대로). `rank = {n: i}` dict를 정렬 key에 쓰고, event를 한 번 돌며 type별 개수와 합(정렬된 event 순서 그대로)과 (화자, type) Counter를 만든다.
- **효과와 무손실 근거**: 100분(cell 3000, type 7)에서 약 10-20 ms, 5분에서 1 ms 미만(정적 추정). (정적 추정) / min과 비교는 원소별로 정확하고, `~(v < thr)`는 NaN까지 오늘의 `continue` 조건과 같다. type별 합은 같은 event 순서로 더한다.

#### EVI-12 · laughter feature의 `np.fft.rfft` 정밀도가 NumPy 주 버전에 따라 달라진다(pyproject는 numpy>=1.26 허용)
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 correctness-bug · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/laughter.py:112-113`
- **내용**: `np.abs(np.fft.rfft(yp[idx] * win, axis=1)) ** 2`의 입력은 float32이다. NumPy 2.0 이상은 단정밀도(complex64)로, 1.x는 float64(complex128)로 계산한 뒤 `spec.astype(np.float32)`가 되므로, 설치된 NumPy에 따라 mel 값이 반올림 수준에서 달라지고 threshold 근처의 laughter 판정이 환경마다 달라질 수 있다. → MSI의 NumPy(평가에 쓰인 환경)가 내는 정밀도를 명시적으로 고정한다: 2.x이면 `scipy.fft.rfft`(입력 정밀도 유지, scipy는 이미 의존성)로 float32 경로를, 1.x이면 `np.fft.rfft(x.astype(np.float64))`로 float64 경로를 고정한다. 어느 쪽인지는 MSI에서 `np.__version__`으로 정한다.
- **효과와 무손실 근거**: 속도 이득은 주장하지 않는다(float32 경로는 메모리가 절반: 블록당 complex128 67 MB 대 complex64 34 MB). 결정성 개선이다. (측정 필요) / MSI에서는 현재 쓰이는 정밀도를 고정하는 것이라 값이 같아야 하나, `scipy.fft`와 `np.fft`가 다른 FFT 구현(반올림)을 쓸 수 있으므로 `np.array_equal`로 확인하고 다르면 NumPy 함수 + 명시적 dtype 쪽을 택한다.

#### EVI-13 · main_speaker 미세 정리: 화자마다 `weights.model_dump()`, turn 전체와 segment 전체 재순회
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 data-structure · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/main_speaker.py:67-83; src/audioanalizer/pipeline/stages/main_speaker.py:99-105; src/audioanalizer/pipeline/stages/main_speaker.py:132-142`
- **내용**: 화자마다 `own_turns = [t for t in turns if ...]`(O(S x Tn)), `_contributions`가 `ctx.stt_segments` 전체를 돌고(O(S x N)), `raw_score`가 `w.model_dump()`와 부호별 total을 다시 계산한다. 60분에서 단계 전체가 0.001 s이다. → turn을 한 번 돌아 화자별 리스트를 만들고, segment를 한 번 돌아 화자별 인덱스 리스트를 만든 뒤 `in_turns` 차집합 크기를 센다. `weights.model_dump()`와 부호별 `total`은 `__call__`에서 한 번 계산해 `raw_score`에 선택 인자로 넘긴다.
- **효과와 무손실 근거**: 화자 10명 이상의 긴 회의에서도 ms 이하이다(코드 정리 수준). (정적 추정) / 같은 정수 개수와 같은 dict 값을 재사용하고, 가중합의 항과 순서는 그대로이다.

#### EVI-06 · event별 화자 귀속이 diar와 turn 전체를 선형 탐색한다(O(E x (D + 2 Tn))): `detect`에서 한 번 만든 정렬 색인 + bisect로 바꾼다
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 algorithmic-complexity · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/audio_events.py:239-256; src/audioanalizer/pipeline/stages/audio_events.py:305-312`
- **내용**: event마다 `speakers_active`가 `ctx.diar_segments` 전체를, `turn_speaker`가 `ctx.turns` 전체를 두 번(list comprehension 2개) 돈다. AST만 쓰면 E가 작지만, laughter detector를 켠 긴 회의(시간당 수백 건)에서는 E 약 500 x (D 약 6000 + Tn 약 3000)으로 수백만 회의 Python 반복이 된다. → `detect` 시작에서 한 번 만든다: diar 인덱스를 start로 정렬한 `order`, `starts`, 끝의 접두 최댓값 `pmax`. `speakers_active`는 `sorted(order[lo:hi])`(원래 리스트 순서)에만 같은 식을 적용해 누적한다. `turn_speaker`의 inside는 turns가 (start, end) 정렬이므로 `hi = bisect_right(turn_starts, start)`, 접두 max로 `lo`를 구하고 [lo, hi)를 뒤에서부터 훑어 `t.end_sec > start`인 가장 큰 start(동률이면 리스트에서 가장 앞)를 고른다. before는 (end, 인덱스) 정렬 배열에서 `end <= start`인 최대 end를 bisect로 찾아 `start <= end + response_window_sec`를 같은 식으로 검사하고, 동률이면 인덱스가 가장 작은 것을 고른다.
- **효과와 무손실 근거**: O(E x (D + Tn))을 O((D + Tn) log + E x (log + 겹치는 수))로 바꾼다. laughter를 켠 100분 회의에서 약 1-2 s(Python 반복당 약 0.25 us x 수백만: 정적 추정, 측정 필요). 기본 설정의 빠른 회의는 ms 이하이다. (정적 추정) / 후보를 필요조건으로 줄일 뿐 판정식과 화자별 누적 순서(diar 리스트 순서)가 같으므로 float 합과 정렬 key가 비트 단위로 같다. `max`의 동률 규칙(첫 원소)을 명시적으로 재현한다.

#### EVI-11 · laughter `features` / `to_8k` / `instances`의 임시 메모리와 Python 루프(detector를 켰을 때만)
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 memory-ram · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/laughter.py:73-79; src/audioanalizer/laughter.py:109-120; src/audioanalizer/laughter.py:141-154; src/audioanalizer/pipeline/stages/audio_events.py:149-154`
- **내용**: 블록마다 `(np.arange(a, b) * HOP)[:, None] + np.arange(N_FFT)`로 (4096, 2048) int64 인덱스(67 MB)를 만들고 `yp[idx]`로 gather한다. dB 변환은 파일 전체 (frames, 128) float32에 임시 배열을 4-7개 만든다(시간당 각 79 MB). `resample_poly(...).astype(np.float32)`와 `db.astype(np.float32)`는 이미 float32여도 복사한다. `instances`는 창마다 Python while 루프를 돈다(시간당 약 19,000회). detector 전체가 AST 시작 전에 순차 실행된다. → `np.lib.stride_tricks.sliding_window_view(yp, N_FFT)[::HOP][a:b] * win`으로 같은 원소의 곱을 만든다(인덱스 배열과 gather 제거). `np.maximum(1e-5, out, out=out)`, `np.log10(out, out=out)`, `out *= 20.0` 등 같은 원소별 연산을 in-place로 하고, `astype(np.float32, copy=False)`를 쓴다. `instances`는 `mask = probs > threshold`의 `np.diff` 경계로 run을 구한 뒤 같은 식으로 s, e, peak를 계산한다.
- **효과와 무손실 근거**: 시간당 일시 RAM 약 300 MB 감소와 블록당 67 MB 감소, CPU는 시간당 0.1 s 수준이다(정적 추정, laughter가 기본 off라 quick suite에는 영향이 없다). 측정 필요: 켠 상태의 peak RAM. (정적 추정) / 각 원소에 같은 연산을 같은 순서와 같은 dtype으로 적용한다(view는 같은 값). in-place는 저장 위치만 바꾼다. `float(out.max())`를 in-place 변환 전에 읽어 두어야 한다.

#### LXS-07 · 화자별 세그먼트·turn 묶음을 단계마다 전체 주사로 다시 만든다: _attach_segment_ids는 화자별 turn × 세그먼트
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 data-structure · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/interaction.py:283-293; src/audioanalizer/pipeline/stages/interaction.py:389-391; src/audioanalizer/pipeline/stages/text_metrics.py:393,650-653,804; src/audioanalizer/pipeline/stages/main_speaker.py:69,99-105; src/audioanalizer/pipeline/stages/assemble.py:65-67; src/audioanalizer/pipeline/base.py:230-231`
- **내용**: `_attach_segment_ids`는 turn마다 그 화자의 세그먼트 전부에 `_overlap`을 호출한다(화자별 turn 수 × 세그먼트 수: 둘 다 T에 비례). `ctx.speaker_segments(spk)`는 호출마다 N 전체를 걸러 2S회(text_metrics 393은 비었는지만 본다, 804), `_speech`의 `utts`(650-653)와 `_contributions`(103)가 화자마다 N 전체를, main_speaker 69와 assemble 67이 화자마다 turn 전체를 다시 돈다. 60분 프로파일에서 `_transcript_counts`를 뺀 interaction 나머지는 0.16 s다. → 세그먼트 인덱스 `by_spk: dict[spk, list[int]]`(stt_segments 순서)와 turn의 화자별 목록을 한 번 만들어(interaction에서 만들어 `ctx.extras`에 fingerprint와 함께 두거나 각 단계 진입 때 한 번 생성) 재사용한다. `_attach_segment_ids`는 화자별 세그먼트의 start 배열과 end의 prefix-max로 `bisect`해 turn과 걸치는 후보만 `_overlap`으로 검사하고 인덱스 오름차순을 유지한다. 393행은 `spk in by_spk`로 바꾼다.
- **효과와 무손실 근거**: 화자별 turn × 세그먼트 항과 약 5S회의 N 주사가 없어진다. 60분에서 상한은 0.16 s(프로파일러 포함)이고 실제는 그 일부다. quick meeting은 1 ms 미만으로 추정한다. 측정 필요. (정적 추정) / 후보 축소는 `_overlap(...) > 0`이 거짓인 세그먼트만 건너뛰고 결과 리스트의 순서(인덱스 오름차순)를 유지한다. 묶음 재사용은 같은 필터 결과다. 테스트로 증명한다.

#### LXS-08 · Lexicons 인스턴스가 런당 최대 3개이고 캐시가 인스턴스별이다: 사전 항목·마커를 사용 시점마다 다시 토큰화
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 caching · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/interaction.py:382; src/audioanalizer/pipeline/stages/text_metrics.py:368; src/audioanalizer/pipeline/stages/stt.py:1262; src/audioanalizer/text/lexicons.py:127-153; src/audioanalizer/text/lexicons.py:302-305; src/audioanalizer/pipeline/stages/text_metrics.py:1453-1462`
- **내용**: interaction, text_metrics, stt가 각각 `Lexicons(data_dir)`를 새로 만든다. `_cached`(lexicons.py:147)는 인스턴스 메서드라 JSON 로드와 파생 구조가 인스턴스마다 다시 만들어진다. `_has_initial_marker`는 문장 처리 중 `tokenize(marker, lang)`를 호출한다(305). `_keyword_excluded`는 호출마다 stopwords + fillers + backchannels 항목 전부를 `tokenize`한다(1458-1459). 60분 프로파일: `tokenize` 28,957회 0.142 s, `is_question` 993회 0.283 s. → (a) `lexicons.get(data_dir)`를 모듈 수준 캐시로 두어 런 안의 세 곳이 한 인스턴스를 쓰게 한다. 키는 해석된 경로와 각 JSON 파일의 (mtime_ns, size)다. (b) 마커별 정규화 토큰열 `[normalize(t) for t in tokenize(marker, lang)]`을 `_cached('initial_marker_keys', ..., lang, ...)`로 언어당 한 번 만든다. (c) `_keyword_excluded(lex, lang)` 결과를 `lex._cached`에 언어당 한 번 둔다.
- **효과와 무손실 근거**: 60분에서 `tokenize` 28,957회 가운데 사전 항목 몫과 JSON 재로드 2회가 줄어든다(상한: 프로파일 기준 0.14 s + 로드 시간). 호출처별 분해는 측정 필요다. quick meeting은 10 ms 수준으로 추정한다. (측정 필요) / `tokenize(entry, lang)`은 (entry, lang)의 결정적 함수이고 사전 내용은 파일 stat 키로 식별된다. 같은 값의 재사용이다.

### 6.11.6 기각 · 중복

- **EVI-03 · fbank를 창마다 다시 계산하지 않고 파일에서 hop 단위 블록으로 한 번만 계산해 창을 잘라 쓴다(프레임 5배 중복 제거)** (`src/audioanalizer/pipeline/stages/audio_events.py:103-105 (호출부 92-100, 창 절단 285-290)`): `round(hop_sec * sr)`가 160의 배수이고 sr = 16000일 때만 적용한다. 프레임 범위 [f0, f1)을 `extractor._extract_fbank_features(audio[160*f0 : 160*(f1-1) + 400], max_length=f1-f0)` + `extractor.normalize`로 계산해 굴러가는 버퍼에 두고(batch당 새 프레임 약 1600개, 버퍼 약 1.4 MB; 100분 파일을 통째로 계산하면 중간 배열이 1 GB를 넘으므로 금지), 창 k = 버퍼[200k : 200k + 1022] + 정규화된 0 프레임(같은 식으로 계산)으로 1024행을 채운다. 꼬리 창은 남은 프레임 수 `total - 200k`만큼만 쓰고 나머지를 같은 pad 값으로 채운다. private API가 없거나 run의 첫 창이 공식 호출과 `np.array_equal`이 아니면 오늘 경로로 fallback한다. **기각 사유**: 검증 탈락. 저장소 쪽 사실은 맞다(창 10.24 s = 1022 프레임, hop 2.0 s = 200 프레임, batch 8; 단 extractor는 clip마다가 아니라 batch마다 clip 8개의 list로 한 번 호출된다). ASTFeatureExtractor 내부(torchaudio kaldi 경로, dither 없음, 고정 mean/std, 1024 zero pad 뒤 정규화)는 .venv 안이라 확인 불가이고, torchaudio는 LICENSES.md:125에 pyannote가 설치한다고만 적혀 있다. 손실 시나리오: 블록의 행 수와 행 위치가 바뀌면 `torch.mm`(MKL sgemm)의 결과가 정렬과 thread 수에 따라 마지막 비트에서 달라질 수 있고, MSI에서 통과한 동일성 테스트가 다른 CPU로 옮겨지지 않으며, run 시작의 첫 창 자기 검사는 나머지 창과 꼬리 창을 증명하지 못한다. 한 비트라도 다르면 fp16 입력이 바뀌는 E3인데 audio event에는 A/B로 판정할 정확도 지표가 없다. 단독 이득이 0.03 s이고 private API(`_extract_fbank_features`) 의존이 생기므로 기각한다. EVI-02가 측정에서 양수로 나오고 직렬 feature 준비 0.4 s가 그 이득을 깎는 것이 확인될 때만 다시 검토한다.

- LCP-03 · 한 프로세스에서 `run` 을 두 번 부르면 AST, laya, accent ECAPA 가 CUDA 에 남은 채 다음 파일의 STT peak 를 맞는다 → **LGP-01**에 병합(같은 변경).

## 6.12 text_metrics · 텍스트 라이브러리

### 6.12.1 알고리즘 분석

**[TXM] text_metrics**

**TXM: text_metrics 알고리즘 분석**

변수: T 오디오 초, S 화자, D diarization 구간, N STT 세그먼트, W 단어, U 토큰, P 화자의 조각(발화가 run에 걸친 부분), F 화자의 floor 구간, V overlap 구간, G 글자 수가 같은 단어 그룹의 크기.

**`TextMetrics._run` (text_metrics.py:366-403)**: 실행당 1회. G(화자 언어) → F(accent + group_relative) → D/E(delivery, content) → H(language_support) 순서다. `ctx.speaker_ids`(O(D) 정렬)를 3회, `ctx.speaker_segments`(O(N))를 화자당 2회 읽는다.

**accent (`_accent`, `_accent_windows`, `_accent_posteriors`; 407-465, 852-914)**: 화자마다 `ctx.speaker_pieces(exclude_overlap=True)`가 `overlap_spans()`를 새로 계산한다(O(D log D), 캐시 없음). 겹치지 않은 음성을 10 s 창으로 잘라 최대 12개를 고르고, 고른 창만 16 kHz로 맞춘 뒤 4개씩 0-패딩 batch로 `ctx.device`의 ECAPA에 넣는다: 화자당 forward 최대 3회, 전체 3S회 이하. 분류기는 (model, device)당 1회 메인 스레드에서 읽는다(R29: 0.27 s). 메모리는 batch당 4×160,000 float32.

**토큰 (`_units`, 576-607)**: 세그먼트당 1회 `tokenize_tagged`, 문자 수에 선형. `_Unit.bare`/`.norm`은 property라 읽을 때마다 정규식 + NFKC를 다시 한다(토큰당 약 8회).

**floor (`_speech`, `_other_floor`, `_timed_runs`, `_mark_turn_context`; 622-796)**: 화자마다 다른 화자의 turn/세그먼트 합집합 O((turns+N) log N), 단어 정렬 O(W_s log W_s), bisect 기반 run 분할이다. 합계 O(S·N log N + W log W)로 T에 준선형이다.

**delivery (`_delivery`, 924-1002)**: 
- `_rate_curve`(1080-1099): 60 s 창마다 `_intersect(base, [창])`이 floor 전체를 약 5회 훑는다: O((T/60)·F), 화자당 2차.
- `_syllable_rates`(1031-1077): 계수기 언어는 토큰당 `count_syllables` 1회(선형). 그 밖의 언어는 조각마다 `subtract_spans(…, overlaps)`가 overlap 전체를 다시 병합한다: O(P·V), 2차. `sorted(nuclei)`와 `overlap_spans()`는 쓰이지 않는 경우에도 화자마다 계산한다.
- `_fillers`/`_self_corrections`(1127-1190): 조각마다 `Tok` 목록과 `_Scan`을 사전별로 따로(2회) 만든다. 선형.
- `_median_one_syllable_sec`(1102-1110): 단어당 `count_syllables` 한 번 더(프로파일 60분: 16,334회 = 단어 수 × 2, 누적 0.598 s).
- `_prolongations`(1269-1287): 단어마다 같은 길이 그룹의 `statistics.median`을 다시 구한다: O(Σ G² log G), 화자 단어 수에 2차. 이 단위에서 가장 큰 초선형 항이다.
- `_repetitions`, `_false_starts`, `_clarity`, `_pause_stats`, `_sentences`: 선형.

**content (`_content`, 1356-1434)**: MATTR은 위치마다 100개짜리 set을 만든다(O(100·n)). 키워드는 O(U)이고 `_keyword_excluded`가 화자·언어마다 사전 항목을 다시 토큰화한다. sentiment는 화자당 `predict_batch` 1회(회전 3개가 한 forward)이며 첫 호출 0.32 s, 이후 0.03 s(R146)다.

**base.py 헬퍼**: `union_spans` O(n log n), `subtract_spans` 정렬 후 한 번 훑기(R144). `overlap_spans`는 호출마다 O(D log D)이고 실행 전체에서 약 2+3S회 같은 값을 계산한다. `speaker_spans`/`speaker_segments`/`speaker_words`는 호출마다 전체를 훑는다.

**비용 집중**: quick meeting의 약 1.15 s(R147)는 텍스트 계산(약 0.1 s)이 아니라 accent 로드 0.27 s, ECAPA forward, laya 첫 predict 0.32 s에 있다(분해는 미측정). 랩톱 프로파일의 순수 텍스트 부분은 60분에 1.47 s이고 `_delivery`가 1.11 s다. 다만 합성 단어의 길이가 모두 같아 `_prolongations`의 정렬이 선형으로 끝나므로 그 2차 항은 프로파일에 드러나지 않는다.

**초선형 항 요약**: (1) `_prolongations` Σ G² log G, (2) 음향 음절 경로 P·V, (3) `_rate_curve` (T/60)·F, (4) 무타이밍 경로 N_untimed·D_s. S에 비례하는 반복(`overlap_spans`, `_other_floor`)은 S가 고정이면 선형이다.

**[TXL] 텍스트 라이브러리**

**TXL: text library 알고리즘 분석**

**tokenize.py.** `tokenize(text, lang)`은 NFC(O(|text|)) 뒤 언어별로 갈린다. 일반 언어는 `_WORD_RE.finditer`(문자당 분기 3개 이하 + 약 300 range의 mark class 조회, O(|text|)), ko는 `split` + eojeol당 `strip_punct`, ja는 fugashi(MeCab lattice) + node당 `_unidic_pos`, zh는 `jieba.posseg`(DAG + HMM, 상수가 크다), th는 `ThaiSegmenter`다. 호출 수는 text_metrics `_units`가 N회, interaction이 segment당 최대 2회(`_is_short_backchannel_text`, `is_backchannel_text`), `is_question`이 끝 문장부호 없는 segment마다 2 + M_init회다(M_init = 언어의 `_initial` marker 수). laptop profile 60분의 28,957회 중 약 85 %가 이 marker 재토큰화로 추정된다(가짜 transcript에 문장부호가 없어 상한이다). import 때 `_mark_class_body`가 131,312 code point를 Python loop로 훑고, 그 class가 세 pattern에 6번 들어가 compile된다. `norm_lang` 63,072회와 `strip_punct` 125,692회(word당 약 7.7회)는 O(|token|) 작업의 반복이다. `sentence_ends`는 O(W)다. `sentences()`는 `_is_boundary`의 `line[start:m.start()].split()` 때문에 경계 없는 긴 줄에서 O(len²)이지만 pipeline(stages, text)에서는 호출이 없다.

**syllables.py.** `count_syllables`는 NFKC + `strip_punct` 뒤 문자 run별 규칙을 더한다. 영어 한 단어에 regex 연산이 약 20개(`_english` 1, `_english_rules`의 sub 2 + findall 1 + hiatus 12 + late 2, `_en_silent_e` 1)이고, ja kanji token은 MeCab parse 1회다. O(|token|)이며 run당 2W회(unit마다 + timed word마다)에 `prolonged` 규칙이 더해진다. 순수 함수다: 입력 밖의 의존은 process 동안 고정된 `_unidic_tagger()`와 module 상수뿐이다.

**lexicons.py.** `Lexicons`는 JSON을 instance당 파일별 1회 읽고 phrase key / rule / question rule / backchannel key를 `(kind, name, lang)`으로 cache한다. 그러나 instance가 run당 3개(stt, interaction, text_metrics)이고 `_load`는 접근마다 O(파일의 언어 수) dict를 새로 만든다. `_Scan`은 piece당 2회(fillers, corrections) 만들어진다: 생성 O(n)(token당 norm 2회, 경계당 regex 2개 + category 검사), `select` O(n × max_n)(slice + tuple + hash), `standalone` O(n)/hit. 합계 O(W × max_n)으로 선형이다. `is_question`은 O(|text| + E_final)에 marker 재토큰화가 붙는다. `is_backchannel_text`는 O(n_tok × (singles + max_n))에 호출마다 O(K) 재구성이 붙는다.

**thai.py.** cluster 경계 n개 위의 DP다. 경계마다 `max_len`(사전 최장 단어) 안의 모든 경계에 대해 slice + frozenset 조회를 한다: O(|run| × K × M̄) 문자 연산(K = max_len 안의 cluster 수, M̄ = 평균 후보 길이), 즉 사전 최장 단어 길이의 제곱에 비례하는 상수다. 메모리는 62,107 단어의 frozenset 하나다.

**numbers.py.** `digit_groups`는 O(token) + text2num `alpha2digit` 1회(바뀌면 difflib 추가)이고, `whisper_digits`가 text와 words에 대해 두 번 돈다. `ja_digit_spans`는 run마다 꼬리 문자열을 복사해 O(|text| × runs), `ja_digit_groups`는 O(spans × tokens)이다. 둘 다 chunk 크기로 묶인다. `foreign_letters`는 O(|text|)에 글자당 `unicodedata.name`이다.

**sentiment.py.** process당 1회 `laya.load`(R146: 2.58 s, tokenizer 1.62 s 중 Rust parse 0.99 s가 GIL 보유)를 `_LOADING` lock 아래에서 하고, runner가 prosody 시작에 `preload` thread로 앞당긴다. `analyze`는 화자당 1회(S회)다: 발화 U_s개 × rotation 3개 질문을 한 `predict_batch`에 넣고 화자별 가중 평균을 O(U_s)로 낸다. 첫 predict 0.32 s, 이후 0.03 s다.

**초선형 항.** 파일 길이 T에 대한 초선형 항은 이 unit 안에 없다. 큰 상수는 (1) Thai DP의 max_len², (2) `is_question`의 N × M_init 토큰화, (3) word당 2회의 `count_syllables`, (4) process당 1회의 import scan과 Laya load다. quick meeting에서 이 unit의 순수 Python 몫은 0.1 s 미만으로 추정되고, 시간은 Laya load와 그 GIL 경합에 있다.

### 6.12.2 후보 요약표

| ID | 제목 | 상태 | 영향 | 정확성 | 공수 | 우선순위 | 기대 효과 |
|---|---|---|---|---|---|---|---|
| TXM-01 | `_prolongations`가 단어마다 같은 길이 그룹의 중앙값을 다시 정렬해 구한다 (화자 단어 수에 2차) | 채택 후보 | A | E0 | XS | P0 | 정렬 비용 약 13 ns x G log2 G는 CPython의 float 정렬 실측 규모와 맞는다. 영어 독백 15,000단어(100분)에서 N² x Σp²(0.13) x log2 G(약 11) x 13 ns ≈ 4 s, 4인 60분 회의는 합계 약… |
| LME-04 | 꼬리 스테이지 모델이 프로세스 수명 동안 GPU에 남는다: 같은 프로세스의 두 번째 run()에서 STT 피크가 6 GB를 넘을 수 있다 | 채택 후보 | B | E0 | S | P1 | 단발 CLI 실행(저장소에서 run()을 부르는 유일한 경로인 cli.py:53)에서는 0 s, 0 MB다. 한 프로세스의 두 번째 run()에서는 종료 시 잔류 1660 MB 중 pyannote와 LID 몫을 뺀 약 1.4-1.5 GB가 STT 피… |
| LXS-03 | text_metrics가 창·조각마다 전체 span 목록을 subtract_spans로 재정렬·주사한다: _rate_curve와 음향 음절 경로의 남은 초선형 항 | 채택 후보 | B | E1 | S | P1 | 영어 60분에서는 프로파일 상한(subtract + union 약 0.11 s, 프로파일러 포함) 안의 약 0.05-0.1 s다. 계수기 없는 언어의 회의에서는 시간당 약 0.5-1.6 s, 100분에서 1.3-4.5 s(T²)로 추정하며 미측정이다… |
| LME-02 | laya 로드의 CPU 이중 스테이징(state dict와 모듈 복사)이 주 프로세스 RAM 피크인지 확인하고 GPU로 직접 적재한다 | 채택 후보 | B | E1 | M | P2 | 확인 불가다. 주 프로세스 RAM 피크(meeting 4925 MB)가 laya 로드 구간이라는 기록이 레지스트리에 없고 laya의 가중치 크기도 모른다. 시간은 load_state_dict 0.42 s가 상한이지만 GPU로의 텐서별 복사로 바뀔 뿐… |
| TXL-01 | Laya tokenizer parse(GIL 보유 약 1 s)를 tail의 Python 작업 옆이 아니라 DiCoW encoder의 GPU 대기 한 구간 안에서… | 채택 후보 | B | E0 | M | P2 | 숨길 수 있는 것은 Rust `from_file` 0.99 s와 Python json 0.32 s의 일부뿐이고, encoder 대기는 batch당 약 1.3 s(5.08-5.20 s / 4, R131)다. AST load 경합 감소는 같은 GIL 시… |
| TXL-02 | Laya의 첫 predict warm-up(0.32 s 대 0.03 s)을 preload thread의 load 직후, `_LOADING` 안으로 옮긴다 | 채택 후보 | C | E1 | S | P2 | 상한은 0.29 s가 아니라 0.19 s 미만이다(preload 뒤 mix_de의 text_metrics 전체가 0.19 s, R146). warm-up이 Python 쪽이면 audio_events와 GIL을 나누고 GPU 쪽이면 AST forwar… |
| LCP-14 | `TextMetrics._accent_calibrated` 가 run 사이에 지워지지 않아 이전 파일의 화자 플래그가 남는다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 속도 이득은 없다. 다중 run 프로세스에서 `group_relative` 가 이전 파일의 상태에 좌우될 가능성을 없앤다. |
| LXS-11 | text_metrics의 _Speech.pieces / words 프로퍼티가 접근마다 리스트를 다시 만든다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 화자당 리스트 재구성 10회 이상이 1회로 줄어든다. 60분에서 수 ms로 추정하는 마이크로 항목이다. |
| TXL-04 | tokenize.py import: `_mark_class_body`의 131,312회 Python loop를 C 수준 iterator로 바꾼다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 측정 필요(`python -X importtime`). static 추정: 현재 loop 131,312회 × 약 0.3-0.5 µs = 40-65 ms(MSI), 변경 뒤 약 10-15 ms. process당 1회이고 prosody child가 이 … |
| TXL-10 | `tokenize(text, 'ja')`가 node마다 UniDic POS를 계산한 뒤 버린다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | ja node당 feature 접근 1회(4개 속성 + join)를 없앤다. 측정 필요: fugashi의 feature parse 비용. fleurs_ja에서는 ms 단위로 추정한다. |
| TXL-11 | hot helper의 exact fast path: `norm_lang` memo, `strip_punct`의 isalnum 지름길, `tokenize_tagg… | 채택 후보(검증 미완) | C | E0 | XS | P2 | profile 기준 합쳐서 60분에 약 0.1-0.15 s(profiler 포함)다. quick meeting에서는 0.01 s 미만이다. |
| TXL-13 | `foreign_letters`: 글자마다 `unicodedata.name`을 부른다. ASCII 지름길과 글자별 memo를 둔다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | Latin 언어의 ASCII transcript는 O(1)이 되고 나머지는 서로 다른 글자 수만큼만 `name`을 부른다. chunk당 수십에서 수백 µs다. |
| TXL-14 | `is_backchannel_text`: 호출마다 singles / max_n을 다시 만들고 interaction이 같은 text를 두 번 tokenize한다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 짧은 segment당 tokenize 1회와 O(K) 재구성 2개를 없앤다. 영어에서는 audio 1시간당 ms 단위이고 zh / ja / th에서는 segmenter 호출 1회씩이다. |
| TXL-15 | `_keyword_excluded`가 화자 × 언어마다 stopword 전부를 다시 tokenize한다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | (S - 1) × E회의 tokenize를 없앤다(E는 stopword 수백 개로 추정). 영어 4화자에서 수 ms, zh에서는 더 크다: 측정 필요. |
| TXM-11 | MATTR이 위치마다 100개짜리 set을 새로 만든다 (O(100·n)) | 채택 후보(검증 미완) | C | E1 | XS | P2 | 위치당 약 3 µs가 0.15 µs로 준다. 화자 15,000단어에서 약 45 ms, 회의 60분에서 약 50 ms다. |
| TXM-13 | `_sentences`의 run 언어 선택이 동률일 때 해시 시드에 따라 달라진다 (결정성 버그) | 채택 후보(검증 미완) | C | E1 | XS | P2 | 속도 이득은 미미하다(run당 O(U·언어 수)가 O(U)로). 이득은 결정성이다: 동률 run에서 같은 입력이 항상 같은 출력을 낸다. |
| TXM-15 | accent가 `classify_batch`의 score/index/label 디코드를 계산해 놓고 버린다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | batch당 커널 1개와 호스트 동기화 1회, 수십 µs에서 1 ms 수준이다. quick meeting 전체로 수 ms 이하다. 측정 필요. |
| TXL-03 | `count_syllables`는 순수 함수다: (token, lang) memo로 word당 2회 계산을 없애고 inline regex를 module 수준으로… | 채택 후보(검증 미완) | C | E1 | S | P2 | 계산 횟수가 2W에서 서로 다른 (token, lang) 수로 준다. 두 번째 pass는 전부 hit다. profile 기준 0.598 s의 절반 이상(60분, profiler 포함)이고 실제로는 audio 1시간당 약 0.2-0.3 s, quick… |
| TXL-05 | `is_question`: `_initial` marker를 호출마다 다시 tokenize하고 문장을 두 번 tokenize한다 | 채택 후보(검증 미완) | C | E0 | S | P2 | 끝 문장부호가 없는 segment에서만 얻는다(문장부호가 있으면 lexicons.py:275-280에서 끝난다). profile(문장부호 없는 가짜 transcript)은 상한으로 60분에 약 0.2 s다. zh / ja / th는 marker마다 … |
| TXL-06 | scriptio-continua 언어: 같은 segment 문자열이 segmenter를 3-4번 탄다. `_segmented` 결과를 (lang, text)로 … | 채택 후보(검증 미완) | C | E1 | S | P2 | continua 언어에서 segment당 segmenter 호출이 3-4회에서 1-2회로 준다. zh(jieba posseg)와 th(DP)에서 의미가 있다: 측정 필요. 영어 item은 이 경로를 타지 않아 변화가 없다. quick suite의 f… |
| TXL-07 | `Lexicons`가 run당 3번 만들어지고 `_load`가 접근마다 파일 전체 key의 dict를 새로 만든다 | 채택 후보(검증 미완) | C | E0 | S | P2 | JSON parse 중복 2-3회와 piece당 dict 재구성(60분 profile에서 약 2,048회)을 없앤다. run당 수 ms에서 수십 ms로 추정한다. 파일 크기를 보지 못했다: 측정 필요. |
| TXL-08 | `_Scan`: token당 norm을 두 번 계산하고, 같은 piece를 fillers와 corrections에서 두 번 만들고, `select`가 token… | 채택 후보(검증 미완) | C | E0 | S | P2 | profile의 0.128 s(60분, 두 scan의 생성) 중 절반 이상과 select의 slice 대부분을 없앤다. audio 1시간당 0.1 s 미만, quick meeting 0.01 s 미만이다. |
| TXL-09 | Thai DP: 시작 위치마다 `max_len` 안의 모든 경계를 slice + 조회한다. prefix별 단어 길이 집합으로 후보를 줄인다 | 채택 후보(검증 미완) | C | E0 | S | P2 | Thai 전용이다. 시작 위치당 후보가 K개(수십)에서 그 prefix의 실제 길이 수로 준다. 측정 필요: words_th.txt의 `max_len`과 긴 Thai 파일의 tokenize 시간. |
| TXL-12 | `whisper_digits`가 숫자 변환을 두 번 돌리고, ja 숫자 코드는 꼬리 문자열 복사와 선형 탐색을 쓴다 | 채택 후보(검증 미완) | C | E0 | S | P2 | `_digit_route`가 참인 route(fine-tune 언어)의 transcript당 `alpha2digit` 1회와 문자열 복사를 없앤다. chunk당 µs에서 ms 단위다. quick suite의 영향은 측정 한계 아래로 본다. |
| TXM-08 | 조각마다 `Tok` 목록과 `_Scan`을 fillers용과 corrections용으로 두 번 만든다 | 채택 후보(검증 미완) | C | E0 | S | P2 | 60분당 약 0.05-0.08 s(0.128 s의 절반 + Tok 생성)다. quick meeting은 약 5 ms다. |
| TXM-09 | `_Unit.bare`/`.norm`, `_Piece.extent`, `_Speech.pieces`/`.words`가 읽을 때마다 다시 계산된다 | 채택 후보(검증 미완) | C | E0 | S | P2 | 60분당 약 0.1 s(`strip_punct` 0.096 s + `normalize` 몫의 대부분)다. quick meeting은 약 10 ms다. |
| TXM-10 | `overlap_spans()`와 `sorted(nuclei)`를 화자마다, 쓰이지 않을 때도 계산한다 | 채택 후보(검증 미완) | C | E0 | S | P2 | S = 8, D = 4,000(100분 회의)에서 약 16회 × 6 ms ≈ 0.1 s다. quick meeting은 1 ms 수준이다. |
| TXM-12 | Lexicons가 호출마다 사전 dict를 다시 만들고, 단계마다 같은 JSON을 다시 읽으며, `_keyword_excluded`를 화자마다 다시 만든다 | 채택 후보(검증 미완) | C | E0 | S | P2 | 조각 3,000개에서 약 30-50 ms, 화자 8명의 `_keyword_excluded`에서 약 5-30 ms(ja는 fugashi 탓에 더 큼), JSON 재파싱에서 수 ms다. 측정 필요. |
| TXM-14 | tokenize.py가 import 때마다 코드 포인트 131,312개를 훑어 결합 문자 클래스를 만든다 | 채택 후보(검증 미완) | C | E0 | S | P2 | 반복당 약 150-300 ns × 131,312 ≈ 프로세스당 20-40 ms다(MSI의 낮은 클럭에서는 더 큼). 측정 필요(`python -X importtime`의 audioanalizer.text.tokenize). |
| TXM-04 | accent ECAPA 분류기를 text_metrics 안이 아니라 기존 preload 스레드에서 미리 읽는다 | 기각 | C | E0 | S | - | 상한은 R29의 0.27 s다. preload 스레드는 laya(실행 중 2.58 s)를 먼저 읽고 accent를 그 뒤에 읽는데, text_metrics는 꼬리 시작 약 2.8 s 뒤에 시작해 첫 단계(F)에서 바로 accent를 요구하므로 대부분… |
| LXS-04 | count_syllables에 캐시가 없고 단어당 두 번 호출된다: (token, lang) 메모 | 중복 | B | E1 | XS | - | 프로파일의 0.598 s / 16,334회는 cProfile 팽창(1.3-2배)을 빼면 60분당 0.30-0.46 s다. 두 번째 호출은 같은 key(`u.bare`와 `strip_punct(w.text)`)라 항상 적중하고 어휘 반복까지 합치면 적… |
| TXM-03 | `count_syllables`를 단어마다 두 번 부른다: (token, lang) 메모이즈 | 중복 | B | E1 | XS | - | 60분당 0.27-0.4 s(프로파일 0.598 s에서 cProfile 팽창을 빼고 적중률 약 90 %를 곱한 값), 100분에서 약 0.5-0.7 s, quick meeting은 0.02-0.04 s다. cache 앞의 `norm_lang` 호출이… |
| TXM-02 | 음절 계수기 없는 언어의 `_syllable_rates`와 무타이밍 경로가 조각마다 overlap/diar 목록 전체를 다시 병합한다 (P·V) | 중복 | B | E1 | S | - | quick suite와 계수기 언어에서는 0이다. 계수기 없는 언어의 회의에서 조각당 union_spans(overlaps) 1-2회(V개 x 약 0.3-0.4 µs)이므로 전형값(조각 1,200, V 500)으로 시간당 약 0.5 s, 활발한 회의… |
| TXM-06 | `_rate_curve`가 60 s 창마다 floor 전체를 약 5회 훑는다 ((T/60)·F) | 중복 | B | E1 | S | - | 화자당 F ≈ 1,500은 과대다(floor 구간은 run 단위라 활발한 회의에서도 화자당 200-400 수준). 창 60 x F 300 x 화자 4 x 약 5회 훑기 x 0.3 µs로 60분에 약 0.1 s, 100분에 0.2-0.4 s로 본다. … |
| TXM-05 | laya의 첫 predict 워밍업(0.32 s 대 0.03 s)을 preload 스레드의 로드 직후로 옮긴다 | 중복 | C | E1 | XS | - | preload 뒤 mix_de의 text_metrics 전체가 0.19 s(R146)이므로 run 안의 첫 predict 초과분은 0.29 s가 아니라 0.19 s 미만이다. tail은 GIL에 묶여 있어(R37) 옮긴 비용의 대부분이 audio_e… |
| TXM-07 | `_has_initial_marker`가 호출마다 의문사 사전 항목 전부를 다시 토큰화한다 | 중복 | C | E0 | XS | - | is_question은 interaction.py:386에서 세그먼트당 한 번만 불린다. 구두점 없는 전사에서 60분당 약 0.12-0.17 s(프로파일 0.283 s 중 marker tokenize 몫, 프로파일러 보정)이고, 구두점이 붙는 기본 … |

상태별: 채택 후보 6, 채택 후보(검증 미완) 23, 기각 1, 중복 6 (합계 36)

### 6.12.3 채택 후보 상세 (영향 S · A · B)

#### TXM-01 · `_prolongations`가 단어마다 같은 길이 그룹의 중앙값을 다시 정렬해 구한다 (화자 단어 수에 2차)
- **등급**: 영향 A · 정확성 E0 · 공수 XS · 우선순위 P0 · 분류 algorithmic-complexity · 분석가 신뢰도 high
- **위치**: `src/audioanalizer/pipeline/stages/text_metrics.py:1269-1287; src/audioanalizer/pipeline/stages/text_metrics.py:974`
- **현재 동작**: 1282-1284행 `ref = statistics.median(group) if len(group) >= _PROLONGATION_MIN_WORDS else overall`가 `for ln, d in durs` 루프 안에 있다. 글자 수가 같은 그룹(크기 G)의 중앙값을 그 그룹의 단어마다 다시 sorted로 구하므로 비용이 Σ_len G_len² log G_len이다. 1271/1273행은 `strip_punct(w.text)`도 단어당 2회 부른다. 랩톱 프로파일의 합성 단어는 길이가 모두 0.37 s로 같아 timsort가 선형으로 끝나므로 이 항이 드러나지 않는다.
- **제안**: 루프 앞에서 `ref_by_len = {ln: statistics.median(g) for ln, g in by_len.items() if len(g) >= _PROLONGATION_MIN_WORDS}`를 한 번 만들고 루프에서는 `ref = ref_by_len.get(ln, overall)`만 읽는다. durs를 만들 때 `b = strip_punct(w.text)`를 한 번만 호출해 `if b`와 `len(b)`에 함께 쓴다. 비교식 `ref > 0 and d > _PROLONGATION_FACTOR * ref`와 순서는 그대로 둔다.
- **기대 효과**: 정렬 비용 약 13 ns x G log2 G는 CPython의 float 정렬 실측 규모와 맞는다. 영어 독백 15,000단어(100분)에서 N² x Σp²(0.13) x log2 G(약 11) x 13 ns ≈ 4 s, 4인 60분 회의는 합계 약 0.4 s, quick meeting은 ms 수준이다. ja/zh의 10-25 s는 단어 수와 길이 분포 가정에 달려 있어 확인 불가다(측정 필요). (분석가 원추정: 정렬 1회를 G·log2(G)·13 ns로 잡는다. 영어 길이 분포(Σp² ≈ 0.13)에서 화자 1명 15,000단어(100분 독백)는 약 4 s가 수 ms로, 회의(화자당 2,500단어/시간)는 화자당 약 0.1 s가 준다. STT 단어가 1-2자인 ja/zh(Σp² ≈ 0.45)는 1시간 독백에서 10-25 s로 추정된다. quick meeting은 1 ms 수준이다. 측정 필요.; 근거 유형: 정적 추정)
- **무손실 근거**: 같은 리스트에 같은 `statistics.median`을 한 번 적용한 값을 재사용할 뿐이다. 그룹 리스트는 루프 중 바뀌지 않으므로 값이 동일하다.
- **잃을 수 있는 것**: 없음. 순수 함수 값의 재사용이고 메모리는 길이 종류 수만큼의 float다.
- **검증 방법**: tests/test_speed_equivalence.py에 옛 구현을 참조로 두고, 무작위 단어(길이 1-12, 0.02 s 격자 지속시간, 0-5,000개)에서 `==`를 확인한다. 60-100분 단일 화자 파일에서 `_prolongations` 타이머를 전후 비교한다.
- **선행 기록**: 없음 (R144의 형제 항, 레지스트리 open lead 22가 재측정 부재를 지적) (검증: 없음)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 구성상 없음 · 판정 유지. 1282-1284행이 단어마다 같은 그룹 리스트에 statistics.median(내부에서 sorted)을 다시 부르는 것을 확인했고, 호출은 974행에서 화자당 한 번 sp.words 전체(언어 무관, timed일 때)로 들어간다. 그룹 리스트는 루프 중 바뀌지 않으므로 길이별 중앙값을 한 번 구해 재사용해도 같은 float이고(NaN이 섞여도 같은 입력 순서라 같다), strip_punct 1회화도 순수 함수의 재사용이다. 비교식과 순서를 그대로 두면 잃는 것이 없고 메모리는 길이 종류 수만큼의 float뿐이다. 긴 단일 화자 파일에서 2차 항이므로 60-100분 독백에서 _prolongations 타이머를 먼저 재서 추정을 확인하고, 옛 구현 대비 `==` 테스트(동일 지속시간, 그룹 크기 2와 3의 경계, 빈 입력)를 붙인다.
- **2차 의견(손실 사냥·레드팀)**: 교정 후 성립 · 허용 · 손실 구성상 없음. 독립 추정: 코드에서 다시 유도했다. 화자 한 명의 비용은 약 13 ns x Σ_len G·G·log2 G (같은 글자 수 그룹 크기 G, 단어마다 sorted 1회)이다. 영어 토큰 길이 분포로 Σp²를 직접 계산하면 약 0.14이고, 15,000단어(100분 독백)는 2.25e8 x 0.14 x 약 11 x 13 ns ≈ 4.5 s가 상한이다. 다만 실제 단어 지속시간은 0.02 s(Whisper) 또는 더 거친 정렬기 격자에 놓여 동률이 많고, timsort의 galloping이 상위 병합 단계의 비교를 줄이므로 실제는 그 절반 수준인 2-4 s로 본다(MSI의 1.5-1.7 GHz 스로틀은 반대로 늘리는 방향). 4인 60분 회의(약 10,000단어)는 균등 분배 시 4 x 2,500² x 0.14 x 9.5 x 13 ns ≈ 0.43 s, 한 명이 절반을 말하면 약 0.6 s다. quick meeting은 화자당 약 220단어로 4 x 220² x 0.14 x 6.5 x 13 ns ≈ 2 ms에 호출 오버헤드 1 ms, quick suite 여섯 항목 합계로도 10 ms 미만(307 s의 0.003 %)이다. strip_punct 1회화는 호출당 약 0.76 µs(프로파일 0.096 s / 125,692회)로 15,000단어에서 약 11 ms다. ja/zh의 10-25 s는 sp.words가 1-2자 단위일 때만 성립하고(18,000자, Σp² 0.45-1.0이면 동률 보정 후에도 11-25 s), 이 파이프라인의 CJK 단어 단위는 확인 불가다. 1269-1287행과 974행(화자당 1회, sp.timed일 때 언어 무관)을 확인했고, 그룹 리스트는 루프 중 바뀌지 않으며 sorted는 복사본을 정렬하므로 길이별 중앙값을 한 번 구해 재사용하면 같은 float이다(max(0.0, nan)은 0.0이라 NaN도 들어오지 않는다). 가장 강한 반론은 이득의 크기다: 측정된 예산(quick suite)에서는 사실상 0이고 A 등급은 한 번도 재지 않은 긴 단일 화자 파일에만 해당하며(open lead 1, 22), 랩톱 프로파일은 지속시간이 모두 0.37 s라 이 항을 숨기므로 근거가 정적 추정뿐이다. 구현 함정은 하나다: `ref_by_len.get(ln, overall)` 대신 `ref_by_len.get(ln) or overall`로 쓰면 그룹 중앙값이 0.0(정렬기가 start == end를 준 단어들)이고 overall > 0일 때 옛 코드는 세지 않던 단어를 세게 되어 prolongations와 total_per_minute가 바뀐다. 따라서 동등성 테스트에 중앙값 0.0 그룹, 그룹 크기 2/3 경계, d == 3 x ref(엄격한 >), 구두점만 있는 단어, end < start, 3단어 미만(None)을 넣고 옛 구현 사본과 `==`로 비교하며, statistics.median 호출 수가 그룹 수 + 1 이하임을 세는 복잡도 가드도 붙인다. 기존 최적화와의 충돌은 없다: text_metrics는 _BESIDE도 _IN_CHILD도 아니어서 본 스레드의 GIL 구간이고 줄어든 시간은 겹침에 가려지지 않으며, 새 구현의 median 호출 수는 옛 것 이하라 짧은 클립에서도 느려지지 않고 메모리는 오히려 임시 복사본이 준다. 표준 라이브러리만 쓰므로 Python 3.11-3.13과 설치된 라이브러리에 대한 의존은 없고, R144(subtract_spans)와는 다른 함수라 중복이 아니다.

#### LME-04 · 꼬리 스테이지 모델이 프로세스 수명 동안 GPU에 남는다: 같은 프로세스의 두 번째 run()에서 STT 피크가 6 GB를 넘을 수 있다
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 memory-vram · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/text/sentiment.py:49-52; src/audioanalizer/text/sentiment.py:211-233; src/audioanalizer/pipeline/stages/audio_events.py:113-117; src/audioanalizer/pipeline/stages/audio_events.py:165-172; src/audioanalizer/pipeline/stages/language_id.py:75-77; src/audioanalizer/pipeline/stages/language_id.py:109-118; src/audioanalizer/pipeline/stages/text_metrics.py:346-350; src/audioanalizer/pipeline/stages/text_metrics.py:467-477; src/audioanalizer/pipeline/runner.py:62-85; src/audioanalizer/pipeline/runner.py:247-315`
- **현재 동작**: laya(`_AGENTS`, 프로세스당 1회 로드), AST(`self._tagger`), LID ECAPA(`self._classifier`), 억양 ECAPA(`_accent_cache`)에는 해제 코드가 없다. `empty_cache`와 `gc.collect`는 runner, diarization.py:822, stt.py, speaker_stt.py에만 있다. registry는 실행 종료 시 CUDA 잔류를 meeting 1660 MB, mix_de 1558 MB로 기록한다. 같은 프로세스에서 run()을 다시 부르면 Granite 로드 뒤 reserved 4550 MB에 이 잔류가 더해져 약 6.1 GB가 된다.
- **제안**: STT 스테이지 시작(첫 로드 전)에 가드를 둔다. 이전 실행의 꼬리 모델이 남아 있고 `torch.cuda.mem_get_info()`의 여유가 라우트 모델의 필요량보다 작으면 `sentiment._AGENTS`와 `_PRELOADS`, `AudioEventsStage._tagger`, `_accent_cache`를 비우고 `gc.collect()`와 `empty_cache()`를 한다. 첫 실행에서는 남은 것이 없으므로 아무 일도 하지 않는다.
- **기대 효과**: 단발 CLI 실행(저장소에서 run()을 부르는 유일한 경로인 cli.py:53)에서는 0 s, 0 MB다. 한 프로세스의 두 번째 run()에서는 종료 시 잔류 1660 MB 중 pyannote와 LID 몫을 뺀 약 1.4-1.5 GB가 STT 피크 4836 MB에 더해져 약 6.2-6.3 GB가 되므로 넘침 위험이 있고 가드가 이를 없애지만, 이 다중 실행 피크는 측정된 적이 없다. (분석가 원추정: 다중 실행 프로세스에서 두 번째 실행부터 STT 구간의 CUDA가 약 1.5 GB 낮아져 공유 메모리로 넘치는 것을 막는다. 단발 CLI 실행에는 변화가 없다(0 s, 0 MB).; 근거 유형: 로그에서 유도)
- **무손실 근거**: 해제된 모델은 다음 사용 때 같은 경로로 다시 로드되어 같은 가중치가 된다. 첫 실행의 연산과 순서는 그대로다.
- **잃을 수 있는 것**: 다중 실행에서 가드가 발동하면 재로드 비용(laya 2.58 s, AST 약 0.2 s)이 든다. 넘침보다 낫지만 카드에 여유가 있을 때는 발동하지 않도록 여유 판정을 보수적으로 잡아야 한다. 벤치 드라이버가 실제로 run()을 여러 번 부르는지는 확인하지 못했다.
- **검증 방법**: 한 프로세스에서 quick meeting을 두 번 돌려 두 번째 실행의 `torch.cuda.max_memory_reserved`를 전후 비교한다. 두 실행의 JSON이 같은지 확인한다. 첫 실행의 타이머가 변하지 않는지 본다.
- **선행 기록**: R42 본문의 'kept for the process either way' 서술과 r17c의 종료 시 잔류 수치. 다중 실행 피크는 기록에 없다. (검증: 없음)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 해제 코드가 없다는 점(_AGENTS 전역, 스테이지 인스턴스의 _tagger / _classifier / _accent_cache)과 잔류 수치(레지스트리 141행: 종료 시 allocated 1660 / 1558 MB)는 확인했다. 다만 잔류에는 첫 실행의 STT 피크에 이미 들어 있는 pyannote와 LID가 포함되어 단순 합산은 과대이고, 'reserved 4550 MB'와 empty_cache 위치 목록은 확인 불가다. bench / scripts / src의 최상위 파일에서 run()을 부르는 곳은 CLI뿐이라 현재 어떤 측정 항목에도 효과가 없다. src에는 mem_get_info를 읽는 코드가 없어 여유 메모리가 출력 결정에 쓰이지 않으므로 해제 여부로 출력이 달라질 경로는 없다. 가드: 첫 실행에서는 속성 검사만 하는 완전한 무동작(추가 gc.collect / empty_cache 없음), CPU-only에서는 생략, 해제 전 preload 스레드 join과 _PRELOADS 동시 정리, runner의 _freeze_gc 앞에서 스테이지별 release 훅으로 호출(STT가 다른 스테이지 내부를 직접 건드리지 않게), 여유가 충분한 카드에서는 발동하지 않는 문턱이다. 문턱이 보수적이면 다중 실행의 warm run이 laya 재로드(2.58 s)만큼 느려진다. 먼저 한 프로세스에서 quick meeting을 두 번 돌려 두 번째 max_memory_reserved와 공유 메모리 사용을 재고, 넘침이 없으면 보류한다.

#### LXS-03 · text_metrics가 창·조각마다 전체 span 목록을 subtract_spans로 재정렬·주사한다: _rate_curve와 음향 음절 경로의 남은 초선형 항
- **등급**: 영향 B · 정확성 E1 · 공수 S · 우선순위 P1 · 분류 algorithmic-complexity · 분석가 신뢰도 medium
- **위치**: `src/audioanalizer/pipeline/stages/text_metrics.py:493-494; src/audioanalizer/pipeline/stages/text_metrics.py:1024-1028; src/audioanalizer/pipeline/stages/text_metrics.py:1055-1062; src/audioanalizer/pipeline/stages/text_metrics.py:1087-1092; src/audioanalizer/pipeline/stages/text_metrics.py:320-329; src/audioanalizer/pipeline/base.py:257-260`
- **현재 동작**: `_rate_curve`는 60 s 창마다 `_length(_intersect(base, [(w0, w1)]))`를 호출한다. `_intersect`는 `subtract_spans(a, subtract_spans(a, b))`이고 `subtract_spans`는 호출마다 두 인자를 `union_spans`로 다시 정렬·병합한다(base.py:257, 260). 화자당 O(T/60 × |base|)다. 텍스트 음절 계수기가 없는 언어의 `elif nuclei:` 분기(1055-1062)는 조각마다 `subtract_spans(..., overlaps)`를 1-2회, 무타이밍 조각은 `_intersect([p.extent], sp.diar)`를 호출해 O(조각 × |overlaps|)가 된다. 60분 프로파일(영어, 계수기 경로)에서 `subtract_spans` 393회 0.082 s, `union_spans` 1,181회 0.086 s다.
- **제안**: 기존 `_SpanIndex`(320-329)에 병합된 span을 [a, b]로 자르는 `clip(a, b)`와 `minus(a, b)`를 넣는다. 둘 다 `bisect`로 시작 위치를 찾아 걸치는 span만 본다. `_rate_curve`는 `base`의 인덱스를 한 번 만들고 창마다 `clip(w0, w1)`의 `(min(e, w1) - max(s, w0))`를 span 순서대로 `sum`한다. `_syllable_rates`는 `overlaps`와 `sp.diar`의 인덱스를 화자당 한 번 만들고 조각마다 `minus` / `clip`을 쓴다. 반환 튜플은 현행 `subtract_spans` 결과와 같은 경계·순서로 만든다.
- **기대 효과**: 영어 60분에서는 프로파일 상한(subtract + union 약 0.11 s, 프로파일러 포함) 안의 약 0.05-0.1 s다. 계수기 없는 언어의 회의에서는 시간당 약 0.5-1.6 s, 100분에서 1.3-4.5 s(T²)로 추정하며 미측정이다. quick suite는 0이다. (분석가 원추정: O(창 × |base|)와 O(조각 × |overlaps|) 항이 O((창 + 조각) × log + 걸치는 span 수)로 줄어든다. 영어 60분에서는 최대 약 0.1 s다(프로파일의 subtract + union 합 0.17 s 중 일부). 계수기 없는 언어의 긴 회의는 측정 필요다(조각 약 1000 × overlap 약 1000 수준이면 화자당 0.1 s 이상으로 추정).; 근거 유형: 정적 추정)
- **무손실 근거**: `base`, `overlaps`, `sp.diar`는 이미 병합된 목록이라 재정렬 결과가 입력과 같다. 잘린 span은 같은 경계값 튜플이고 `sum`의 덧셈 순서(span 순)도 같아 `floor_sec`과 `_count_in`이 비트 단위로 같다. 테스트로 증명한다.
- **잃을 수 있는 것**: 병합되지 않은 목록이 들어오는 경로를 놓치면 결과가 달라진다. 1057행의 `own`은 단어 span이라 병합이 필요하므로 그 `union_spans(own)`은 유지해야 한다. 길이 0인 교집합 처리(`if cur < e`, `hs > cur`)를 그대로 재현해야 한다.
- **검증 방법**: 무작위 span 목록에서 `clip` / `minus`와 현행 `subtract_spans` / `_intersect`의 결과 목록이 같은지 본다. 영어와 계수기 없는 언어(text counter를 monkeypatch) 합성 대화에서 `Delivery` 전체가 같은지 본다. 100분 회의에서 text_metrics 타이머를 다시 잰다(등록부 리드 22).
- **선행 기록**: R144 (subtract_spans 선형화는 채택됐다. 그 뒤 재측정이 없고, 이 건은 호출 측 반복이라는 다른 항이다) (검증: 일부 선행)
- **검증 판정**: 사실 확인 · 이득 타당 · 손실 없을 것으로 예상(테스트 필요) · 판정 유지. base(subtract_spans 출력), overlaps(base.py:204의 union_spans 결과), sp.diar(speaker_spans)가 모두 병합 목록임을 확인했으므로 bisect 절단의 전제가 성립한다. _rate_curve의 잘린 구간과 sum 순서는 현행과 같고, 음절 경로는 정수 합(_count_in)과 뒤에서 다시 병합되는 구간뿐이라 결정이 뒤집힐 곳이 없다. TXM-02와 TXM-06을 이 건으로 합치되, 이 건에 없는 735행(_untimed_runs)을 TXM-02에서 가져오고, 새 minus를 따로 구현하기보다 절단한 목록을 기존 subtract_spans에 넘겨 구현을 하나로 유지하는 편이 안전하다. 가드는 own의 union_spans 유지, own이 빈 경우 처리, clip / 절단 결과와 현행 subtract_spans / _intersect의 무작위 `==` 테스트, text counter를 monkeypatch한 Delivery 전체 동일성 테스트다. overlaps 인덱스는 화자당이 아니라 run당 한 번이면 된다(TXM-10과 함께 처리). 100분 회의의 text_metrics 타이머(open lead 22)를 먼저 잰다.
- **동일 제안(병합됨)**: TXM-02, TXM-06

#### LME-02 · laya 로드의 CPU 이중 스테이징(state dict와 모듈 복사)이 주 프로세스 RAM 피크인지 확인하고 GPU로 직접 적재한다
- **등급**: 영향 B · 정확성 E1 · 공수 M · 우선순위 P2 · 분류 memory-ram · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/text/sentiment.py:211-250 (laya.load는 226행, _guard_construction은 236-250행); src/audioanalizer/pipeline/runner.py:139-142; src/audioanalizer/pipeline/runner.py:203-212`
- **현재 동작**: registry R146에 따르면 laya는 꼬리 구간의 preload 스레드에서 CPU의 `load_state_dict`(189개 복사, 0.42 s) 뒤 `.to(cuda)`(0.35 s)로 올라간다. 체크포인트 텐서와 모듈 파라미터가 RAM에 동시에 있다가 GPU로 간다. 전체 파이프라인 항목(meeting 4925 MB, mix_de 4838 MB)은 오디오 길이와 무관하게 비슷하고 ASR 항목(2263-4003 MB)보다 높다. sentiment.py의 로드 코드와 laya 내부는 읽지 못했으므로 가설이다.
- **제안**: 먼저 laya 로드 전후의 RSS를 20 ms 간격으로 샘플링해 피크 구간인지 확인한다. 맞으면 `sentiment._guard_construction`이 감싸는 구간에서 (a) 모듈을 먼저 device로 옮긴 뒤 `load_state_dict`가 CPU에서 GPU로 한 번만 복사하게 하거나 (b) `load_state_dict(assign=True)` 뒤 `.to(device)`를 쓴다. 두 경우 모두 `_dtypelock.LOCK` 아래에서 실행한다.
- **기대 효과**: 확인 불가다. 주 프로세스 RAM 피크(meeting 4925 MB)가 laya 로드 구간이라는 기록이 레지스트리에 없고 laya의 가중치 크기도 모른다. 시간은 load_state_dict 0.42 s가 상한이지만 GPU로의 텐서별 복사로 바뀔 뿐이라 0-0.2 s로 본다. (분석가 원추정: 측정 필요. RAM은 모델 크기 한 벌만큼 순간 사용이 준다(0.35 s의 `.to(cuda)`로 보아 수백 MB에서 약 1 GB). 시간은 CPU 복사 0.42 s가 빠질 수 있다(text_metrics가 기다리는 Laya 로드 2.6 s의 일부).; 근거 유형: 측정 필요)
- **무손실 근거**: 같은 fp32 바이트가 같은 파라미터에 들어간다. 모든 파라미터와 버퍼의 sha256, 그리고 고정 문장 집합의 감성 확률을 비트 단위로 비교해 증명한다.
- **잃을 수 있는 것**: laya 내부 경로를 바깥에서 바꾸므로 laya 버전(0.4.30)에 묶인다. `assign=True`는 파라미터의 dtype과 device를 체크포인트 쪽으로 따르므로 fp32 일치를 확인해야 한다. 예기치 않은 상황에서는 지금 경로로 폴백해야 한다.
- **검증 방법**: psutil로 laya.load 구간의 RSS 피크를 전후 비교하고 파라미터 해시와 tests/test_sentiment.py 출력의 동일성을 본다. quick meeting의 text_metrics 타이머와 peak RAM을 A/B한다.
- **선행 기록**: R145(토크나이저 GIL 때문에 laya.load를 밖에서 자르지 못함: 다른 부분), R146/open lead 17(load_state_dict 0.42 s, .to 0.35 s가 이름만 올라 있음) (검증: 일부 선행)
- **검증 판정**: 사실 부분 확인 · 이득 불명 · 손실 없을 것으로 예상(테스트 필요) · 판정 가드 조건부 유지. 인용한 49-52행은 전역 변수뿐이고 실제 로드는 _agent의 `laya.load(model_id)` 한 줄(226행)이다. 내부 순서(build_model, load_state_dict, .to)는 laya 소유라 바깥에서 바꾸려면 build_model을 감싸는 monkeypatch가 필요하다. 'CPU 이중 스테이징이 RAM 피크'라는 전제는 가설이다: 꼬리 구간에서는 STT 모델이 이미 해제되어 있고 피크는 STT의 로드 구간일 가능성이 크므로, 1단계인 RSS 샘플링에서 피크가 laya 구간이 아니면 이 건은 종료한다. 진행하더라도 (b) assign=True는 파라미터 dtype이 체크포인트를 따라가 E3가 될 수 있으므로 텐서별 dtype / shape 일치 확인 없이는 금지하고, (a)는 laya가 고르는 device와 같을 때(CPU-only에서는 무동작)만 적용하며 버전(0.4.30)이나 구조가 다르면 현행 경로로 폴백해야 한다. 가장 강한 반론은 서드파티 내부 의존으로 유지보수성과 견고성이 깎인다는 점과 R23(GPU 직접 적재가 더 느리고 피크가 높았음), R145(바깥에서 정확히 자를 수 없음)다. 증명은 전 파라미터와 버퍼의 sha256과 고정 문장의 확률 비트 동일성이다.

#### TXL-01 · Laya tokenizer parse(GIL 보유 약 1 s)를 tail의 Python 작업 옆이 아니라 DiCoW encoder의 GPU 대기 한 구간 안에서 미리 한다
- **등급**: 영향 B · 정확성 E0 · 공수 M · 우선순위 P2 · 분류 concurrency · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/text/sentiment.py:55-76,211-233; src/audioanalizer/pipeline/stages/text_metrics.py:352-358; src/audioanalizer/pipeline/runner.py:142,203-212; src/audioanalizer/pipeline/stages/speaker_stt.py:337-355,550-556`
- **현재 동작**: `preload`는 thread 하나에서 `_agent(model_id)`, 즉 `laya.load` 전체를 돈다(sentiment.py:67-76, 220-226). R146에 따르면 run 안에서 2.58 s이고 그중 tokenizer가 1.62 s다(Rust `from_file` 0.99 s가 GIL을 놓지 않고, Python json이 0.32 s). runner가 prosody 시작에 부르므로 이 GIL 보유가 audio_events의 AST load와 겹친다(lead 16: AST load 1.90-2.05 s, 단독 0.2 s).
- **제안**: `sentiment.preload_tokenizer(cfg)`를 추가한다: laya가 process 안에 두는 parsed tokenizer cache(R146: 'laya caches the parsed tokenizer per process only')만 채우는 daemon thread다. 시작 지점은 speaker_stt가 DiCoW batch의 encoder forward를 queue에 넣은 직후, 첫 host sync 직전이다. 가정: 그 대기가 batch당 약 1.3 s의 단일 GIL-free 구간이다(encoder 5.1-5.2 s / 4 batch, lead 10; speaker_stt.py는 읽지 않았다). weight load와 `.to(cuda)`는 지금처럼 prosody 시작의 `preload`가 `_LOADING` 아래에서 한다(tokenizer 단계는 cache hit). laya에 그런 loader가 없거나 예외가 나면 `_guard_construction`처럼 아무것도 하지 않아 현재 동작이 남는다.
- **기대 효과**: 숨길 수 있는 것은 Rust `from_file` 0.99 s와 Python json 0.32 s의 일부뿐이고, encoder 대기는 batch당 약 1.3 s(5.08-5.20 s / 4, R131)다. AST load 경합 감소는 같은 GIL 시간을 다시 센 것이라 더할 수 없으므로 회의 item 0-1.0 s(기대 약 0.4 s)이고 DiCoW가 없는 item은 0이다. (분석가 원추정: parse가 대기 안에 다 들어가면 tail에서 Rust parse 0.99 s(최대 tokenizer 1.62 s)가 빠지고 AST load의 경합분(약 1.85 s)의 일부가 준다: 회의 item 약 0.5-1.5 s. 대기보다 길면 얻는 것이 없다. 측정 필요: DiCoW batch별 sync 대기 길이와 그 안에서의 parse 시간.; 근거 유형: 측정 필요)
- **무손실 근거**: 같은 load를 같은 입력으로 다른 시각에 할 뿐이다. tokenizer 객체와 모델 입력, 출력은 그대로다.
- **잃을 수 있는 것**: RAM: tokenizer가 수 초 일찍 올라와 speaker_stt 구간의 RAM이 그 크기만큼 는다(크기 미측정, 회의 peak RAM 5289 MB 시점과 겹치는지 확인 필요). 속도: parse가 대기보다 길면 main thread가 남은 시간만큼 멈춘다(R145의 'a stall wherever it runs'). DiCoW가 돌지 않는 run에는 적용 지점이 없다. laya 내부 이름에 기대므로 버전이 바뀌면 조용히 효과가 사라진다.
- **검증 방법**: 회의 item A/B(fresh CLI wall, speaker_stt / audio_events / text_metrics timer, peak RAM / CUDA)와 출력 JSON 동일성을 본다. fake laya 모듈 test로 `preload_tokenizer` 뒤 `_agent`가 같은 agent를 주는지, loader 부재와 예외에서 현재 동작으로 떨어지는지 확인한다.
- **선행 기록**: R145, R146, R142, R37, lead 16-17. 다른 점: 기록된 시도는 load 전체를 Python 작업 옆에 겹쳤다(GIL 분할). 여기서는 VRAM을 쓰지 않는 tokenizer만 떼어 main thread가 GIL을 놓고 있는 단일 GPU 대기에 넣는다. (검증: 기각 이력 있으나 새 각도)
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 가능 · 판정 가드 조건부 유지. `preload`가 `laya.load` 전체를 thread 하나에서 돌고 runner가 prosody 시작에 부른다는 것은 맞다(sentiment.py:67-76, runner.py:142). 확인 불가인 가정이 둘이다: laya 안에 밖에서 채울 수 있는 tokenizer cache와 loader가 있는지(.venv는 읽지 않았다), encoder 대기가 약 1.3 s의 단일 GIL-free 구간인지(`_encode_many`는 kernel을 queue에 넣기만 하고 첫 sync는 읽지 않은 stt_models.py의 `transcribe_many` 안에 있다). R145의 기각 이유('a stall wherever it runs')는 parse가 대기를 벗어나는 만큼 그대로 적용되며, tokenizer 전체 1.62 s는 대기 1.3 s보다 길다. 손실 시나리오: `_features_ahead` worker(speaker_stt.py:553-555)가 같은 구간에서 GIL을 못 얻어 다음 batch의 feature가 늦는다, tokenizer와 json 임시 객체가 speaker_stt 구간의 RAM에 일찍 올라온다(크기 미측정), tail의 `_agent`가 진행 중인 parse와 laya cache에서 경합한다. guard: laya 자신의 loader를 같은 인자로만 부른다, `nxt`가 없는 마지막 batch에서만 시작한다, `_agent` 앞에서 join한다, 이름이 없거나 예외가 나면 아무것도 하지 않는다. 먼저 batch별 sync 대기 길이와 parse의 시작과 끝 시각을 재고, 회의 item의 fresh CLI wall과 speaker_stt timer와 peak RAM이 A/B에서 나빠지지 않을 때만 채택한다.

### 6.12.4 채택 후보 (영향 C: 미세 최적화 · 코드 건강)

#### TXL-02 · Laya의 첫 predict warm-up(0.32 s 대 0.03 s)을 preload thread의 load 직후, `_LOADING` 안으로 옮긴다
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 model-lifecycle · 분석가 신뢰도 low
- **위치**: `src/audioanalizer/text/sentiment.py:55-76,162-170,211-233; src/audioanalizer/pipeline/stages/text_metrics.py:1408-1416`
- **내용**: R146에 따르면 첫 `predict_batch`는 0.32 s, 그 뒤는 0.03 s다('a warm-up cost, no fix'). 그 첫 호출은 text_metrics의 첫 화자 `analyze`(text_metrics.py:1412) 안, main thread의 critical path에서 일어난다. `preload`의 thread는 `_agent(model_id)`로 load만 하고 끝난다(sentiment.py:67-72). → `_agent(model_id, warm=None)`으로 바꾼다: load가 성공해 `_AGENTS[model_id]`를 채운 직후, 같은 `with _LOADING` 안에서 `warm(agent)`를 부른다. `preload`만 `warm=lambda a: _predict(a, ['.'], _questions(cfg.laya_option_rotations))`를 넘기고 결과와 예외를 버린다(진짜 호출이 다시 올린다). lock 안이므로 main의 `analyze`는 warm-up이 끝난 agent만 받고, 두 thread가 같은 agent와 tokenizer를 동시에 쓰지 않는다.
- **효과와 무손실 근거**: 상한은 0.29 s가 아니라 0.19 s 미만이다(preload 뒤 mix_de의 text_metrics 전체가 0.19 s, R146). warm-up이 Python 쪽이면 audio_events와 GIL을 나누고 GPU 쪽이면 AST forward와 겹쳐(R37, R142) 0-0.15 s, 기대값은 0에 가깝다. (측정 필요) / dummy 입력의 forward 한 번을 더 하고 결과를 버린다. eval mode의 forward가 상태를 남기지 않으면 뒤의 확률은 bit 단위로 같다. A/B의 sentiment 값 동일성으로 증명한다.
- **검증 판정**: 사실 부분 확인 · 이득 과대 · 손실 가능 · 판정 가드 조건부 유지. 코드 사실은 맞지만 '느려지지는 않는다'는 틀렸다: main이 `_LOADING`에서 기다리는 짧은 파일에서는 dummy predict의 정상 비용(약 0.03 s)만큼 늦어지고, 첫 호출 비용이 입력 shape이나 allocator에 달린 것이면 dummy 비용 전체가 손해다. CPU-only에서는 dummy forward가 순수한 추가 CPU 작업이다. 출력 위험: 첫 predict가 thread로 가면 main의 모델 생성이 process-wide default dtype을 바꾼 순간과 겹칠 수 있고, laya가 첫 호출에서 tensor를 cache하면 뒤의 확률이 달라진다(laya 내부는 확인 불가). guard: CUDA에서만 한다, warm을 `_dtypelock` 아래에서 돌린다, warm의 예외를 load의 except와 따로 삼켜 `_LOAD_ERRORS`를 건드리지 않는다, main이 이미 `analyze`에 와 있으면 warm을 건너뛴다. 먼저 run 안의 첫 predict 시간과 그 구성(GPU 대 Python)을 재고, 초과분이 0.05 s 미만이면 버린다. 채택은 `content.sentiment` 완전 일치와 audio_events / text_metrics timer 합이 줄 때만 한다.
- **동일 제안(병합됨)**: TXM-05

#### LCP-14 · `TextMetrics._accent_calibrated` 가 run 사이에 지워지지 않아 이전 파일의 화자 플래그가 남는다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 correctness-bug · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/text_metrics.py:346-350,384,407-435,1645-1669`
- **내용**: `_accent_calibrated[spk]` 는 classifier 를 얻은 뒤에만 쓰이고(435행) 어디서도 지워지지 않는다. `_accent` 가 일찍 return 하는 경로(backend off, 모델 없음, window 없음, classifier 실패)는 값을 건드리지 않는다. 384행은 `.get(spk, False)` 로 읽는다. 화자 id 는 파일마다 같은 이름으로 다시 매겨지므로, `DEFAULT_STAGES` 를 재사용하는 둘째 run 에서 이전 파일의 True 가 `_group_relative` 로 들어갈 수 있다. → `_run` 시작 때 `self._accent_calibrated.clear()` 를 한다. 주석 'loaded once per run' 에 맞게 run 단위 상태로 만든다.
- **효과와 무손실 근거**: 속도 이득은 없다. 다중 run 프로세스에서 `group_relative` 가 이전 파일의 상태에 좌우될 가능성을 없앤다. (정적 추정) / 첫 run 은 dict 가 비어 있어 동작이 같다. 둘째 run 은 새 프로세스와 같은 초기 상태가 된다.

#### LXS-11 · text_metrics의 _Speech.pieces / words 프로퍼티가 접근마다 리스트를 다시 만든다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 data-structure · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/text_metrics.py:297-306; src/audioanalizer/pipeline/stages/text_metrics.py:938-974; src/audioanalizer/pipeline/stages/text_metrics.py:1045,1068,1106,1130,1136`
- **내용**: `pieces`는 `[p for r in self.runs for p in r.pieces]`를, `words`는 `[w for r in self.runs for w in r.words]`를 접근할 때마다 새로 만든다. `_delivery` 한 번에 `sp.pieces`가 `langs()` 호출(938, 945, 950, 1068)과 954, 957, 1045, 1106, 1130, 1136에서 10회 이상 만들어진다. 화자당 O(조각 수)가 10회 이상 반복된다. → `_speech()`가 `_Speech`를 만들 때 `pieces`와 `words`를 한 번 계산해 필드로 넣거나 `functools.cached_property`로 바꾼다. `runs`는 `_mark_turn_context`(673) 뒤에 확정되므로 그 뒤에 계산한다.
- **효과와 무손실 근거**: 화자당 리스트 재구성 10회 이상이 1회로 줄어든다. 60분에서 수 ms로 추정하는 마이크로 항목이다. (정적 추정) / `runs`가 `_Speech` 생성 뒤 바뀌지 않으면 매번 만들어지던 리스트와 내용·순서가 같다.

#### TXL-04 · tokenize.py import: `_mark_class_body`의 131,312회 Python loop를 C 수준 iterator로 바꾼다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 import-startup · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/text/tokenize.py:46-67; src/audioanalizer/text/tokenize.py:85-100; src/audioanalizer/pipeline/stages/stt.py:181-183`
- **내용**: import 때 `_mark_class_body()`가 `range(0x20000)`과 240 code point를 Python loop로 돌며 `unicodedata.category(chr(cp)).startswith('M')`를 부른다(131,312회 × 호출 3개). 결과(`\UXXXXXXXX` escape로 쓴 약 300 range)는 `_WORD_RE`에 2번, `_GRAPHEME_FALLBACK_RE`에 3번, `_EDGE_PUNCT_RE`에 1번 들어가 compile된다. stt.py:181-183이 module 수준에서 text package를 import하므로 모든 process의 시작 경로에 있다(lead 14: 'the run's own modules 1.7-1.98 s'). → block마다 `s = ''.join(map(operator.itemgetter(0), map(unicodedata.category, map(chr, block))))`를 만들고 `re.finditer('M+', s)`의 `(m.start() + base, m.end() - 1 + base)`를 range로 쓴다(base는 0과 0xE0100). predicate(category 첫 글자가 M), 순서, block 안 인접 병합이 같아 반환 문자열이 같다. 선택 사항: range를 escape 대신 문자 그대로 써서 sre parser의 escape 처리 약 3,600회를 줄인다(같은 code point 집합).
- **효과와 무손실 근거**: 측정 필요(`python -X importtime`). static 추정: 현재 loop 131,312회 × 약 0.3-0.5 µs = 40-65 ms(MSI), 변경 뒤 약 10-15 ms. process당 1회이고 prosody child가 이 module을 import하면 그쪽에서도 얻는다. (측정 필요) / 같은 unicodedata 표에서 같은 predicate로 같은 range 문자열을 만든다. test가 실행 중인 interpreter에서 옛 함수와 새 함수의 출력 문자열을 `==`로 비교한다.

#### TXL-10 · `tokenize(text, 'ja')`가 node마다 UniDic POS를 계산한 뒤 버린다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/text/tokenize.py:210-215; src/audioanalizer/text/tokenize.py:232-236; src/audioanalizer/text/tokenize.py:301-304; src/audioanalizer/pipeline/stages/stt_models.py:2349-2359`
- **내용**: ja tagger(236)는 node마다 `_unidic_pos(node)`(feature의 pos1-4 `getattr` + join)를 계산하지만 `tokenize`(304)는 `[tok for tok, _ in _segmented(tagger, text)]`로 tag를 버린다. `tokenize(text, 'ja')`는 aligner 입력(`japanese_units`, chunk마다), interaction, `_has_initial_marker`, lexicon key 생성에서 불린다. → `_surface_tagger(lang)`(`@cache`)를 둔다: ja는 `lambda text: [node.surface for node in unidic(text)]`, zh / th는 기존 tagger에서 surface만 뽑는다. `tokenize`는 이것에 `_segmented`와 같은 순서로 `strip_punct`와 빈 token 제거를 적용한다. `tokenize_tagged`는 그대로다.
- **효과와 무손실 근거**: ja node당 feature 접근 1회(4개 속성 + join)를 없앤다. 측정 필요: fugashi의 feature parse 비용. fleurs_ja에서는 ms 단위로 추정한다. (측정 필요) / 같은 MeCab parse의 같은 node에서 surface만 읽는다. token 열은 그대로다.

#### TXL-11 · hot helper의 exact fast path: `norm_lang` memo, `strip_punct`의 isalnum 지름길, `tokenize_tagged`의 이중 NFC, `sentence_ends`와 `script_of`의 지름길
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 other · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/text/tokenize.py:135-140; src/audioanalizer/text/tokenize.py:143-177; src/audioanalizer/text/tokenize.py:180-183; src/audioanalizer/text/tokenize.py:309-318; src/audioanalizer/text/tokenize.py:415-421`
- **내용**: profile 60분: `norm_lang` 63,072회 0.101 s cum, `strip_punct` 125,692회 0.096 s cum(매번 `_EDGE_PUNCT_RE.sub`). `tokenize_tagged`는 비-continua 언어에서 `_nfc`와 `norm_lang`을 한 뒤 `tokenize`를 불러 같은 일을 다시 한다(313-317, 294-296). `sentence_ends`는 token마다 `_strip_end` + `trailing.search`를, `script_of`는 문자마다 범위 비교를 한다. → (a) `norm_lang`에 `lru_cache(maxsize=1024)`. (b) `strip_punct`: `if token.isalnum(): return token`(`\w`는 alnum 또는 '_'이므로 alnum만 있는 문자열에서는 두 alternative 모두 match하지 않는다). (c) `tokenize`의 본문을 `_tokenize_core(nfc_text, lang_norm)`로 떼어 `tokenize_tagged`가 직접 부른다. (d) `sentence_ends`: `s`의 끝 문자가 alnum이면 바로 `False`(closer도, Ps / Pi도, 문장부호 run도 아니다). (e) `script_of`: `token.isascii()`면 alpha가 하나라도 있을 때 'Latin', 없으면 'other'.
- **효과와 무손실 근거**: profile 기준 합쳐서 60분에 약 0.1-0.15 s(profiler 포함)다. quick meeting에서는 0.01 s 미만이다. (로그에서 유도) / 각 지름길은 원래 경로가 같은 값을 내는 입력 조건에서만 탄다. 조건의 근거를 제안의 괄호 안에 적었다.

#### TXL-13 · `foreign_letters`: 글자마다 `unicodedata.name`을 부른다. ASCII 지름길과 글자별 memo를 둔다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 caching · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/text/numbers.py:475-493; src/audioanalizer/pipeline/stages/stt.py:2294-2301`
- **내용**: `_foreign_script`가 fine-tune route의 transcript마다 부른다. 글자마다 `unicodedata.category(ch)`, `_LATIN_EXTRA` 검사, `_script(ch)`(`unicodedata.name(ch, '').split(' ')[0]`: 이름 문자열 생성 + split)를 한다. → allowed를 정한 뒤 `if text.isascii(): return ''`를 둔다(ASCII letter의 이름은 모두 LATIN으로 시작하고 allowed는 항상 LATIN을 포함한다). `_script`에 `lru_cache(maxsize=4096)`을 둔다.
- **효과와 무손실 근거**: Latin 언어의 ASCII transcript는 O(1)이 되고 나머지는 서로 다른 글자 수만큼만 `name`을 부른다. chunk당 수십에서 수백 µs다. (정적 추정) / `_script`는 글자의 순수 함수다. ASCII 문자열은 원래 경로에서도 빈 문자열을 낸다.

#### TXL-14 · `is_backchannel_text`: 호출마다 singles / max_n을 다시 만들고 interaction이 같은 text를 두 번 tokenize한다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/text/lexicons.py:312-354; src/audioanalizer/pipeline/stages/interaction.py:456-466`
- **내용**: 매 호출이 `singles = [k[0] for k in keys if len(k) == 1]`와 `max_n = max(len(k) for k in keys)`를 key 전체에서 다시 만들고(343-344), token마다 `any(_is_repetition(tok, s) for s in singles)`로 single 전부를 훑는다. `_is_short_backchannel_text`는 직전에 `tokenize(seg.text, lang)`(463)을 하고, truthiness만 보려고 `lex.backchannels(lang)`(466)으로 list를 만든다. → `_backchannel_keys`가 `(keys, singles tuple, singles frozenset, max_n)`을 cache한다. token은 먼저 `tok in singles_set`을 보고 아니면 기존 loop를 돈다. `is_backchannel_text(text, lang, toks=None)`으로 호출부의 `tokenize` 결과를 받는다(안의 `_compact`는 그대로). truthiness는 `bool(keys)`로 본다.
- **효과와 무손실 근거**: 짧은 segment당 tokenize 1회와 O(K) 재구성 2개를 없앤다. 영어에서는 audio 1시간당 ms 단위이고 zh / ja / th에서는 segmenter 호출 1회씩이다. (정적 추정) / 같은 key 집합에서 같은 파생값을 재사용한다. `any(...)`의 결과는 순서를 바꿔도 같은 bool이다.

#### TXL-15 · `_keyword_excluded`가 화자 × 언어마다 stopword 전부를 다시 tokenize한다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 caching · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/text_metrics.py:1453-1462; src/audioanalizer/pipeline/stages/text_metrics.py:1499-1504; src/audioanalizer/text/lexicons.py:147-151`
- **내용**: `_keywords`의 `excluded` dict는 화자마다 새로 시작한다(1499). 그래서 `_keyword_excluded(lex, lang)`이 화자 × 언어마다 stopwords + fillers + backchannels의 모든 entry를 `tokenize`한다(1458-1461): S × E회이고 ja / zh / th는 entry마다 segmenter를 탄다. → `Lexicons.keyword_excluded(lang)`을 `_cached('kwx', 'stopwords', lang, build)`로 두고 frozenset을 돌려준다(build는 지금의 `_keyword_excluded` 본문). `_keywords`는 membership만 본다.
- **효과와 무손실 근거**: (S - 1) × E회의 tokenize를 없앤다(E는 stopword 수백 개로 추정). 영어 4화자에서 수 ms, zh에서는 더 크다: 측정 필요. (정적 추정) / 같은 lexicon과 같은 언어에서 같은 집합을 재사용한다.

#### TXM-11 · MATTR이 위치마다 100개짜리 set을 새로 만든다 (O(100·n))
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 algorithmic-complexity · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/text_metrics.py:1376-1381`
- **내용**: 1378-1380행 `len(set(tokens[i : i + _MATTR_WINDOW])) / _MATTR_WINDOW`를 n-99개 위치마다 실행한다. 슬라이스 복사와 해시 삽입이 각각 100회다. → 창 안 토큰의 개수를 담는 dict와 고유 수 카운터를 유지한다. 한 칸 밀 때 나가는 토큰의 개수를 줄이고(0이면 고유 수 -1), 들어오는 토큰의 개수를 늘려(1이면 +1) `uniq / _MATTR_WINDOW`를 같은 순서로 `vals`에 넣는다. `_mean(vals)`와 `round`는 그대로 둔다.
- **효과와 무손실 근거**: 위치당 약 3 µs가 0.15 µs로 준다. 화자 15,000단어에서 약 45 ms, 회의 60분에서 약 50 ms다. (정적 추정) / 각 창의 고유 수는 같은 정수이고 `/100`도 같은 float다. `vals`의 원소와 순서가 같아 평균의 비트가 같다.

#### TXM-13 · `_sentences`의 run 언어 선택이 동률일 때 해시 시드에 따라 달라진다 (결정성 버그)
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 correctness-bug · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/text_metrics.py:1301-1302`
- **내용**: 1302행 `lang = max(set(langs), key=langs.count)`는 두 언어의 토큰 수가 같으면 set의 순회 순서로 승자를 정한다. 문자열 해시는 프로세스마다 무작위(PYTHONHASHSEED)라 실행마다 달라질 수 있다. 이 lang은 `sentence_ends`와 `ends_with_terminal`의 종결 부호 집합을 고르며, 지금은 el만 ';'이 추가되므로 그리스어와 다른 언어가 동률인 run에서 문장 수와 완결 비율이 달라진다. `langs.count`는 언어 수만큼 리스트 전체를 다시 훑는다. → `lang = Counter(langs).most_common(1)[0][0]`으로 바꾼다. 동률이면 먼저 나온 언어가 선택된다(`most_common`은 안정 정렬). 토큰 수 가중은 지금과 같다.
- **효과와 무손실 근거**: 속도 이득은 미미하다(run당 O(U·언어 수)가 O(U)로). 이득은 결정성이다: 동률 run에서 같은 입력이 항상 같은 출력을 낸다. (정적 추정) / 동률이 아니면 결과가 같다. 동률이면 지금 코드가 낼 수 있는 두 값 중 하나로 고정되므로 새 출력은 항상 현재 코드의 가능한 출력 안에 있다.

#### TXM-15 · accent가 `classify_batch`의 score/index/label 디코드를 계산해 놓고 버린다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/text_metrics.py:901-905; src/audioanalizer/ecapa.py:1334-1343`
- **내용**: `_accent_posteriors`는 `out_prob, _score, _index, _labels = clf.classify_batch(...)`에서 `out_prob`만 쓴다. `classify_batch`는 batch마다 `torch.max`와 `label_encoder.decode_torch(index)`(GPU에서 호스트로 읽기 + 라벨 조회)를 추가로 실행한다. 화자당 최대 3회, 전체 3S회다. → `EcapaClassifier`에 `out_prob`만 돌려주는 메서드(`encode_batch` 뒤 `self.mods["classifier"](emb).squeeze(1)`, no_grad)를 추가하고 `_accent_posteriors`가 이를 쓴다. 메서드가 없는 객체(테스트 fake)는 지금의 `classify_batch` 경로로 간다.
- **효과와 무손실 근거**: batch당 커널 1개와 호스트 동기화 1회, 수십 µs에서 1 ms 수준이다. quick meeting 전체로 수 ms 이하다. 측정 필요. (측정 필요) / `out_prob`를 만드는 연산과 입력은 같다. 그 뒤의 max와 디코드만 뺀다.

#### TXL-03 · `count_syllables`는 순수 함수다: (token, lang) memo로 word당 2회 계산을 없애고 inline regex를 module 수준으로 올린다
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 caching · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/text/syllables.py:186-198; src/audioanalizer/text/syllables.py:353-377; src/audioanalizer/pipeline/stages/text_metrics.py:1048; src/audioanalizer/pipeline/stages/text_metrics.py:1104-1109; src/audioanalizer/text/lexicons.py:564`
- **내용**: 결과는 (token, lang)과 process 동안 고정된 값(module 표, `@cache`된 `_unidic_tagger()`와 UniDic 사전)에만 달려 있다. 그런데 word마다 두 번 계산한다: `_syllable_rates`가 unit마다(text_metrics.py:1048), `_median_one_syllable_sec`가 timed word마다(1108). laptop profile 60분: 16,334회(= 2 × 8,167 word), 0.598 s cum. 영어 한 단어에 regex 연산이 약 20개이고 356, 370, 371의 `re.sub`는 pattern 문자열을 매번 `re`의 cache에서 찾는다. → 본문을 `_count_cached(token, lang_norm)`(`functools.lru_cache(maxsize=65536)`)로 옮기고 `count_syllables`는 `norm_lang(lang)`과 `token or ''`만 한 뒤 부른다. syllables.py:356, 370, 371의 pattern 3개와 tokenize.py:339, 423의 `^\W+`를 module 수준 compiled pattern으로 올린다. test용으로 `count_syllables.cache_clear`를 내놓는다.
- **효과와 무손실 근거**: 계산 횟수가 2W에서 서로 다른 (token, lang) 수로 준다. 두 번째 pass는 전부 hit다. profile 기준 0.598 s의 절반 이상(60분, profiler 포함)이고 실제로는 audio 1시간당 약 0.2-0.3 s, quick meeting 약 0.02 s로 추정한다. (로그에서 유도) / 값이 의존하는 모든 것(token 문자열, 정규화된 lang)이 key이고 나머지 의존은 process 동안 불변이다. cached == uncached를 test로 증명한다.
- **동일 제안(병합됨)**: LXS-04, TXM-03

#### TXL-05 · `is_question`: `_initial` marker를 호출마다 다시 tokenize하고 문장을 두 번 tokenize한다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/text/lexicons.py:168-176; src/audioanalizer/text/lexicons.py:288-308; src/audioanalizer/pipeline/stages/interaction.py:386`
- **내용**: `_has_initial_marker`(302-308)는 호출마다 `self.question_markers(lang)`(파일 전체 key의 dict 재구성 + list 2개 복사)을 부르고 marker마다 `[normalize(t) for t in tokenize(marker, lang)]`를 다시 한다. 문장은 `_has_final_ending`(292)과 여기(303)에서 두 번 tokenize되고, scriptio continua에서는 `_compact(sentence)`가 두 번(290, 296) 계산된다. laptop profile 60분: is_question 993회 0.283 s cum, tokenize 28,957회의 약 85 %가 여기서 온 것으로 추정한다(question_markers.json은 읽지 않았다). → `_cached('initial', 'question_markers', lang, build)`로 marker별 key list(빈 key 제외, 파일 순서)를 한 번만 만든다. 비-continua 언어는 `is_question`에서 `raw = tokenize(final, lang)`을 한 번 구해 두 helper에 넘긴다: final 쪽은 `raw`를 뒤에서부터 `_compact`해 첫 비어 있지 않은 값을, initial 쪽은 `normalize(strip_punct(t))` list를 쓴다. continua 언어는 `flat = word`로 재사용한다.
- **효과와 무손실 근거**: 끝 문장부호가 없는 segment에서만 얻는다(문장부호가 있으면 lexicons.py:275-280에서 끝난다). profile(문장부호 없는 가짜 transcript)은 상한으로 60분에 약 0.2 s다. zh / ja / th는 marker마다 segmenter를 타므로 더 크다(N × M_init segmenter 호출 제거): 측정 필요. quick meeting 0.01 s 미만. (로그에서 유도) / marker key는 (marker, lang)의 순수 함수이고 segmenter는 `_tagger`의 `@cache`로 process 동안 고정이다. 비교식 `toks[:len(key)] == key`와 marker 순서는 그대로다.
- **동일 제안(병합됨)**: TXM-07

#### TXL-06 · scriptio-continua 언어: 같은 segment 문자열이 segmenter를 3-4번 탄다. `_segmented` 결과를 (lang, text)로 memo한다
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 caching · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/text/tokenize.py:276-283; src/audioanalizer/text/tokenize.py:301-318; src/audioanalizer/text/lexicons.py:303; src/audioanalizer/text/lexicons.py:339; src/audioanalizer/pipeline/stages/interaction.py:463-466; src/audioanalizer/pipeline/stages/text_metrics.py:584`
- **내용**: ja / zh / th에서 한 segment의 text가 `_is_short_backchannel_text`의 `tokenize`(interaction.py:463), 바로 이어 `is_backchannel_text`(lexicons.py:339), 문장부호 없는 경우 `_has_initial_marker`(lexicons.py:303), text_metrics `_units`의 `tokenize_tagged`(584, word로 재조립한 문자열)에서 각각 segmenter 전체를 돈다. `tokenize`는 tag를 버리지만 `_segmented`를 매번 새로 부른다(tokenize.py:304). → `_segmented_cached(lang, nfc_text) -> tuple[tuple[str, str | None], ...]`를 `functools.lru_cache(maxsize=4096)`로 두고 `tokenize`와 `tokenize_tagged`가 그 결과를 list로 복사해 돌려준다. `use_segmenter=False`와 tagger 없는 fallback 경로는 그대로다.
- **효과와 무손실 근거**: continua 언어에서 segment당 segmenter 호출이 3-4회에서 1-2회로 준다. zh(jieba posseg)와 th(DP)에서 의미가 있다: 측정 필요. 영어 item은 이 경로를 타지 않아 변화가 없다. quick suite의 fleurs_ja에서는 ms 단위다. (정적 추정) / segmenter는 같은 문자열에 같은 출력을 내고(tokenize.py 안에는 사전을 바꾸는 호출이 없다) key가 (lang, NFC text) 전부다. cached == uncached를 test로 증명한다.

#### TXL-07 · `Lexicons`가 run당 3번 만들어지고 `_load`가 접근마다 파일 전체 key의 dict를 새로 만든다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/text/lexicons.py:127-151; src/audioanalizer/pipeline/stages/stt.py:1262; src/audioanalizer/pipeline/stages/interaction.py:382; src/audioanalizer/pipeline/stages/text_metrics.py:368; src/audioanalizer/pipeline/stages/text_metrics.py:1131; src/audioanalizer/pipeline/stages/text_metrics.py:1173`
- **내용**: stt의 `_check_labels`, interaction, text_metrics가 각자 `Lexicons(data_dir)`를 만들어 같은 JSON(stopwords, backchannels, question_markers 등)을 다시 읽고 parse하며 `_cache`(phrases, rules, qrules, bc)도 stage마다 버린다. `_load`(139-141)는 `_list`가 불릴 때마다 `{k: v ... if not k.startswith('_')}`를 새로 만들고 `_list`는 `list(v)`로 복사한다. `lex.fillers(p.lang)`(text_metrics.py:1131)와 `lex.correction_markers(p.lang)`(1173)는 piece마다 불린다(profile: 1,024 piece). → (a) `Lexicons.shared(data_dir)`: `(resolve된 경로, 각 json의 (st_mtime_ns, st_size))` key의 module dict에서 instance를 재사용하고 세 호출부가 이를 쓴다. (b) `_load` 결과를 `self._lang_only[name]`에 한 번만 만든다. (c) truthiness만 보는 호출부용 `has_entries(name, lang)`을 두고 `_list`의 복사는 유지한다. (d) `distinctive_function_words` 결과를 `_cached`에 둔다.
- **효과와 무손실 근거**: JSON parse 중복 2-3회와 piece당 dict 재구성(60분 profile에서 약 2,048회)을 없앤다. run당 수 ms에서 수십 ms로 추정한다. 파일 크기를 보지 못했다: 측정 필요. (정적 추정) / 같은 파일에서 같은 parse 결과를 재사용할 뿐이다. 반환 list는 지금처럼 복사본이다.

#### TXL-08 · `_Scan`: token당 norm을 두 번 계산하고, 같은 piece를 fillers와 corrections에서 두 번 만들고, `select`가 token마다 max_n개의 slice를 만든다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/text/lexicons.py:118-121; src/audioanalizer/text/lexicons.py:509-529; src/audioanalizer/text/lexicons.py:602-615; src/audioanalizer/pipeline/stages/text_metrics.py:1143-1151; src/audioanalizer/pipeline/stages/text_metrics.py:1177-1183`
- **내용**: `Tok.norm`은 property라 접근마다 `normalize(strip_punct(text))`를 계산하는데 `__init__`가 512와 514에서 token마다 두 번 부른다. 한 piece가 `find_fillers`와 `find_corrections`에서 각각 `[u.tok() for u in p.units]`와 `_Scan`을 새로 만들어 index / norms / punct / brk를 두 번 구한다(profile: lexicons.py:509가 2,048회 = 2 × 1,024 piece, 0.128 s cum). `select`(610-615)는 token마다 `max_n`개 길이의 slice + tuple + dict 조회를 한다. → (1) `norms_all = [t.norm for t in toks]`를 한 번 구해 `index`와 `norms`를 거기서 만든다. (2) flags와 무관한 부분(index, toks, norms, punct, brk)을 담는 frame을 `Lexicons.scan_frame(toks, lang, pause_min_sec)`로 만들고 두 find 함수가 `frame=`으로 받아 `best`만 새로 둔다. (3) `_phrases`가 `첫 token -> 내림차순 길이 tuple`도 cache하고 `select`는 `firsts.get(self.norms[i])`가 None이면 바로 넘어가며, 있으면 그 길이만 같은 내림차순으로 시도한다.
- **효과와 무손실 근거**: profile의 0.128 s(60분, 두 scan의 생성) 중 절반 이상과 select의 slice 대부분을 없앤다. audio 1시간당 0.1 s 미만, quick meeting 0.01 s 미만이다. (로그에서 유도) / 같은 norm 값을 재사용하고, 후보는 첫 token이 일치하는 key로만 좁히되 길이 순서가 같아 `best`의 각 칸이 같다.

#### TXL-09 · Thai DP: 시작 위치마다 `max_len` 안의 모든 경계를 slice + 조회한다. prefix별 단어 길이 집합으로 후보를 줄인다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 algorithmic-complexity · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/text/thai.py:61-65; src/audioanalizer/text/thai.py:84-103`
- **내용**: `segment_run`은 경계 k마다 `limit = min(len(run), start + self.max_len)`까지의 모든 경계 j에서 `run[start:end] in self.words`를 한다(95-103). `max_len`은 62,107 단어 전체의 최장 길이 하나다. 비용은 O(|run| × K × M̄) 문자 연산(K = max_len 안의 cluster 수)이고 대부분의 후보는 사전에 없다. → `self._lens2: dict[str, frozenset[int]]`(2글자 이상 단어의 첫 2글자 -> 길이 집합)와 `self._one: frozenset[str]`(1글자 단어)를 둔다. 안쪽 loop는 `lens = self._lens2.get(run[start:start + 2], ())`를 구해 `end - start == 1`이면 `_one` 조회, 그 밖에는 `end - start in lens`일 때만 slice / 조회하고 `end - start > max(lens)`면 멈춘다. 짧은 clip이 느려지지 않도록 index는 누적 segment 길이가 문턱(예: 2,000자)을 넘을 때 처음 만든다.
- **효과와 무손실 근거**: Thai 전용이다. 시작 위치당 후보가 K개(수십)에서 그 prefix의 실제 길이 수로 준다. 측정 필요: words_th.txt의 `max_len`과 긴 Thai 파일의 tokenize 시간. (측정 필요) / 사전에 있는 모든 단어는 자기 길이가 그 prefix의 집합에 들어 있어 여전히 시도된다. 건너뛰는 후보는 원래도 `best`를 바꾸지 않던 것들이고 j별 갱신은 서로 독립이다.

#### TXL-12 · `whisper_digits`가 숫자 변환을 두 번 돌리고, ja 숫자 코드는 꼬리 문자열 복사와 선형 탐색을 쓴다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:1071-1073; src/audioanalizer/text/numbers.py:192-210; src/audioanalizer/text/numbers.py:282-293; src/audioanalizer/text/numbers.py:327-338`
- **내용**: `whisper_digits`는 `numbers.to_digits(out.text, ...)`(안에서 `digit_groups(text.split())`)와 `numbers.digit_groups(tokens, ...)`를 따로 불러 transcript마다 `alpha2digit`(바뀌면 `difflib.SequenceMatcher`도)를 두 번 돈다. ja: `ja_digit_spans`가 run마다 `after = text[b:]`와 `rest = run + after`로 꼬리를 복사하고, `ja_digit_groups`는 span마다 `range(len(tokens))`를 두 번 훑는다(328-329). → `whisper_digits`: `tokens == out.text.split()`이면 groups를 한 번만 구하고 text는 `to_digits`와 같은 식(`lead + ' '.join(...)`)을 그 groups에 적용하는 `numbers.apply_groups`로 만든다. 다르면 지금처럼 두 번 부른다. ja: `text.startswith(x, b)` / `text.startswith(k, a)` 형태로 복사 없이 비교하고, `i = bisect_right(starts, a) - 1`, `j = bisect_left(ends, b) + 1`을 쓴다.
- **효과와 무손실 근거**: `_digit_route`가 참인 route(fine-tune 언어)의 transcript당 `alpha2digit` 1회와 문자열 복사를 없앤다. chunk당 µs에서 ms 단위다. quick suite의 영향은 측정 한계 아래로 본다. (정적 추정) / token list가 같으면 `digit_groups`의 결과가 같고 text 조립식이 `to_digits`와 같다. `starts`와 `ends`는 비감소라 bisect가 같은 index를 준다.

#### TXM-08 · 조각마다 `Tok` 목록과 `_Scan`을 fillers용과 corrections용으로 두 번 만든다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/text_metrics.py:1141-1151; src/audioanalizer/pipeline/stages/text_metrics.py:1172-1183; src/audioanalizer/text/lexicons.py:382-386; src/audioanalizer/text/lexicons.py:403-406; src/audioanalizer/text/lexicons.py:509-529`
- **내용**: `_fillers`와 `_self_corrections`가 같은 조각에 각각 `[u.tok() for u in p.units]`와 `_Scan(toks, lang, flags)`를 만든다. `_Scan.__init__`은 토큰마다 `t.norm`을 두 번(512, 514행) 구하고, 인접 쌍마다 정규식 2개와 `_has_break_punct`로 punct/brk를 만든다. 이 배열은 toks와 `pause_min_sec`에만 의존해 두 사전에서 같다. 랩톱 60분에서 2,048회, 누적 0.128 s다. → 조각당 Tok 목록을 한 번 만들어 `_Piece`에 보관한다. `_Scan`에는 index/toks/norms/punct/brk를 공유하고 flags와 `best`만 새로 두는 `with_flags(flags)`를 추가한다. `Lexicons`에는 미리 만든 scan을 받는 진입점을 둔다. `__init__`의 norm은 한 번만 계산해 index와 norms에 함께 쓴다. `phrases`가 비면 scan을 만들지 않고 빈 리스트를 돌려준다.
- **효과와 무손실 근거**: 60분당 약 0.05-0.08 s(0.128 s의 절반 + Tok 생성)다. quick meeting은 약 5 ms다. (로그에서 유도) / punct/brk/norms는 같은 입력에서 같은 연산으로 한 번 계산한 값의 재사용이다. `best`와 flags는 사전별로 따로 둔다.

#### TXM-09 · `_Unit.bare`/`.norm`, `_Piece.extent`, `_Speech.pieces`/`.words`가 읽을 때마다 다시 계산된다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/text_metrics.py:242-248; src/audioanalizer/pipeline/stages/text_metrics.py:267-269; src/audioanalizer/pipeline/stages/text_metrics.py:297-306; src/audioanalizer/text/lexicons.py:118-121`
- **내용**: `_Unit.norm`은 호출마다 `strip_punct`(정규식)와 NFKC + lower를 실행하며 토큰당 약 8회 읽힌다(391, 1218-1229, 1372, 1506행과 `Tok.norm` 4회). 랩톱 60분에서 `strip_punct`는 125,692회로 단어당 약 7.7회다. `_Speech.pieces`/`.words`는 화자당 20회 안팎 리스트를 새로 만들고 `_Piece.extent`는 매번 min/max를 훑는다. → `bare`와 `norm`을 `functools.cached_property`로 바꾼다(`_spread`의 `replace`는 새 객체라 캐시를 물려받지 않는다). `_Unit.tok()`이 만드는 `Tok`에 이미 계산된 norm을 넘긴다. `_Speech.pieces`/`.words`는 `_speech`가 runs를 확정한 뒤 한 번 만든 리스트로 두고 `_Piece.extent`도 캐시한다.
- **효과와 무손실 근거**: 60분당 약 0.1 s(`strip_punct` 0.096 s + `normalize` 몫의 대부분)다. quick meeting은 약 10 ms다. (로그에서 유도) / surface와 units가 생성 뒤 바뀌지 않는 객체의 순수 파생 값을 재사용한다.

#### TXM-10 · `overlap_spans()`와 `sorted(nuclei)`를 화자마다, 쓰이지 않을 때도 계산한다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/text_metrics.py:1039-1040; src/audioanalizer/pipeline/stages/text_metrics.py:419-422; src/audioanalizer/pipeline/base.py:182-212; src/audioanalizer/pipeline/base.py:168-170`
- **내용**: `_syllable_rates`는 첫 두 줄에서 `sorted(ctx.syllable_nuclei_sec)`와 `ctx.overlap_spans()`를 화자마다 무조건 계산하지만, 둘 다 계수기 없는 언어의 `elif nuclei:` 분기에서만 쓰인다. accent의 `speaker_pieces(exclude_overlap=True)`도 화자마다 `overlap_spans()`를 다시 구한다. 실행 전체에서 같은 값을 약 2+3S회 계산한다(각 O(D log D)). `speaker_ids`는 `_run`에서 3회 정렬된다. → `_run`에서 `overlaps`와 정렬된 nuclei를 지연 계산하는 작은 지역 객체를 만들어 `_syllable_rates`와 `_accent`에 넘긴다. `Context.speaker_spans`/`speaker_pieces`에는 `overlap: list | None = None` 인자를 추가해 넘겨받은 값을 쓰게 한다. nuclei 유무 판정은 `bool(ctx.syllable_nuclei_sec)`로 한다. `speaker_ids`는 지역 변수로 한 번만 읽는다.
- **효과와 무손실 근거**: S = 8, D = 4,000(100분 회의)에서 약 16회 × 6 ms ≈ 0.1 s다. quick meeting은 1 ms 수준이다. (정적 추정) / `diar_segments`는 diarization.py:193에서 한 번 대입된 뒤 src에서 다시 대입되거나 append되지 않는다. 단계 안에서 같은 입력의 같은 함수 값을 재사용한다.

#### TXM-12 · Lexicons가 호출마다 사전 dict를 다시 만들고, 단계마다 같은 JSON을 다시 읽으며, `_keyword_excluded`를 화자마다 다시 만든다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 caching · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/text/lexicons.py:127-145; src/audioanalizer/pipeline/stages/text_metrics.py:1131; src/audioanalizer/pipeline/stages/text_metrics.py:1173; src/audioanalizer/pipeline/stages/text_metrics.py:1453-1462; src/audioanalizer/pipeline/stages/text_metrics.py:1499-1504; src/audioanalizer/pipeline/stages/text_metrics.py:368; src/audioanalizer/pipeline/stages/interaction.py:382`
- **내용**: `_list`는 호출마다 `_load`의 dict comprehension(파일의 모든 언어 키)과 `list(v)` 복사를 한다. `lex.fillers(p.lang)`(1131행)와 `lex.correction_markers(p.lang)`(1173행)는 조각마다 불린다(2P회). `_keyword_excluded`는 화자·언어마다 stopwords + fillers + backchannels 항목을 다시 토큰화한다. interaction, text_metrics, stt가 각각 새 `Lexicons`를 만들어 같은 JSON을 다시 파싱한다. → `_load(name)`의 결과를 인스턴스에 name별로 캐시한다. `_fillers`/`_self_corrections`는 언어별 `_lexicon_usable` 판정을 (lang, delimits_words) 키의 지역 dict로 재사용한다. `_keyword_excluded`는 `_run`이 만든 `dict[lang, set]`을 화자 간에 공유한다. 원시 JSON은 (경로, st_mtime_ns, st_size) 키의 모듈 수준 `lru_cache`로 단계 간에 공유한다.
- **효과와 무손실 근거**: 조각 3,000개에서 약 30-50 ms, 화자 8명의 `_keyword_excluded`에서 약 5-30 ms(ja는 fugashi 탓에 더 큼), JSON 재파싱에서 수 ms다. 측정 필요. (정적 추정) / 사전 내용과 언어만으로 정해지는 값을 재사용한다. `support.skip`은 setdefault라 첫 호출의 기록이 같다.

#### TXM-14 · tokenize.py가 import 때마다 코드 포인트 131,312개를 훑어 결합 문자 클래스를 만든다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 import-startup · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/text/tokenize.py:46-66; src/audioanalizer/text/tokenize.py:92-100`
- **내용**: `_MARKS = _mark_class_body()`가 모듈 import 시 `range(0x20000)`과 `range(0xE0100, 0xE01F0)`의 모든 코드 포인트에 `unicodedata.category(chr(cp)).startswith("M")`를 실행한다. 이어서 이 클래스를 여러 번 포함한 정규식 3개를 컴파일한다. 프로세스마다, tokenize를 import하는 자식 프로세스마다 다시 든다. 레지스트리 open lead 14는 '실행 자체 모듈 1.7-1.98 s'를 미검토로 남겼다. → `unicodedata.unidata_version`별(3.11: 14.0.0, 3.12: 15.0.0, 3.13의 버전) 범위 문자열 리터럴 표를 모듈에 두고, 표에 버전이 있으면 그 값을, 없으면 지금의 `_mark_class_body()`를 쓴다. 정규식 컴파일은 그대로 둔다.
- **효과와 무손실 근거**: 반복당 약 150-300 ns × 131,312 ≈ 프로세스당 20-40 ms다(MSI의 낮은 클럭에서는 더 큼). 측정 필요(`python -X importtime`의 audioanalizer.text.tokenize). (측정 필요) / 리터럴은 같은 Unicode 버전에서 함수가 내는 문자열과 같다. 모르는 버전은 계산 경로로 간다.

### 6.12.6 기각 · 중복

- **TXM-04 · accent ECAPA 분류기를 text_metrics 안이 아니라 기존 preload 스레드에서 미리 읽는다** (`src/audioanalizer/pipeline/stages/text_metrics.py:352-358; src/audioanalizer/pipeline/stages/text_metrics.py:467-477; src/audioanalizer/pipeline/stages/text_metrics.py:845-849; src/audioanalizer/pipeline/runner.py:139-142; src/audioanalizer/pipeline/runner.py:203-212; src/audioanalizer/text/sentiment.py:55-76; src/audioanalizer/config.py:378`): `preload`에서 `_accent`와 같은 조건(`accent_backend == "ecapa"`, `ctx.audio` 존재, `accent_model_for`가 모델을 주고 겹치지 않은 1 s 이상 조각이 있는 화자가 있음)으로 필요한 모델 집합을 구한다. 같은 preload 스레드에서 laya 로드 뒤에 `_accent_cache`를 채운다(R4: 배경 로드는 한 번에 하나). 캐시 접근은 키별 lock으로 감싸고, 메인이 먼저 도착하면 지금처럼 스스로 읽는다. `ecapa.load_from_snapshot`은 `_dtypelock.guard`로 감싸고 스레드는 `__call__`의 finally에서 join한다. **기각 사유**: 기존 기각 사유 유효. 사실 서술은 맞다(accent는 메인에서 지연 로드되고 preload는 laya만 읽으며 기본 accent_languages는 en뿐이다). 그러나 꼬리 구간은 GIL에 묶여 있고 그 겹침 자리는 이미 laya 로드가 다 쓰고 있다(AST 로드가 0.2 s에서 2.05 s로 늘어난 원인). yaml과 모듈 생성 위주의 0.27 s를 더 얹으면 R37(배치 간 차이 0.06 s)과 R142(시간만 이동)의 이유가 그대로 적용된다. 손실 위험도 있다: ecapa.py에는 _dtypelock 참조가 없어 스레드에서 ECAPA를 지으면 AST 생성과 기본 dtype 경합이 새로 생기고, _accent_cache에 lock이 필요하며, GIL 경합으로 audio_events가 느려질 수 있다. laya preload가 text_metrics 시작보다 0.3 s 이상 먼저 끝난다는 실측이 나오기 전에는 계획에 넣지 않는다.

- LXS-04 · count_syllables에 캐시가 없고 단어당 두 번 호출된다: (token, lang) 메모 → **TXL-03**에 병합(같은 변경).
- TXM-03 · `count_syllables`를 단어마다 두 번 부른다: (token, lang) 메모이즈 → **TXL-03**에 병합(같은 변경).
- TXM-02 · 음절 계수기 없는 언어의 `_syllable_rates`와 무타이밍 경로가 조각마다 overlap/diar 목록 전체를 다시 병합한다 (P·V) → **LXS-03**에 병합(같은 변경).
- TXM-06 · `_rate_curve`가 60 s 창마다 floor 전체를 약 5회 훑는다 ((T/60)·F) → **LXS-03**에 병합(같은 변경).
- TXM-05 · laya의 첫 predict 워밍업(0.32 s 대 0.03 s)을 preload 스레드의 로드 직후로 옮긴다 → **TXL-02**에 병합(같은 변경).
- TXM-07 · `_has_initial_marker`가 호출마다 의문사 사전 항목 전부를 다시 토큰화한다 → **TXL-05**에 병합(같은 변경).

## 6.13 개발 루프 (벤치 · 평가 · 파인튜닝 스크립트 · 테스트 · A/B 하니스)

### 6.13.1 알고리즘 분석

**[DEV] 벤치 · 평가 · 테스트 · A/B 하니스**

**DEV: bench / evaluation / tests / A/B harness 알고리즘 분석**

기호: W_r, W_h = 참조/가설 단어 수, U = 발화 수, S_r, S_h = 참조/가설 화자 수, F = T/0.01 (DER 프레임 수), B = bootstrap 반복 2000.

**evaluation/metrics.py**
- `align` (48-87): 전체 Levenshtein DP이다. 행마다 numpy 연산 약 13개 (int64 임시 배열 약 10개, `np.where` 2회가 int64를 만든 뒤 uint8로 대입)를 실행하고, 삽입 사슬은 `np.minimum.accumulate`로 푼다. 시간 O(W_r·W_h), 메모리 backpointer W_r·W_h 바이트 (20k x 20k = 400 MB, docstring 53행). 역추적은 Python 루프 O(W_r+W_h)이다. 유일한 초선형 항이며 회의 채점 시간을 지배한다.
- `word_errors` (90-98): `align` 1회 후 op를 센다.
- `cp_word_errors` (101-126): n = max(S_r, S_h)일 때 n² 셀 모두에 `word_errors`를 실행하고 Hungarian으로 배정한다. 셀 넓이의 합이 W_r·W_h이므로 전역 DP 1회와 같은 비용이다.
- `diarization_errors` (155-193): 화자 x 프레임 bool 행렬, collar는 참조 구간마다 슬라이스 2회, 공통 시간은 int64 행렬곱 (BLAS 아님) O(S_r·S_h·F), Hungarian. 메모리 (S_r+S_h)·F 바이트. 선형이며 작다.
- `merge_word_segments` (196-213): 화자마다 전체 단어를 다시 거르고 정렬한다. O(S·W + W log W).
- `bootstrap_rate_ci`, `paired_rate_difference_ci` (216-251): `picks` B x U int64 행렬. O(B·U) 시간과 메모리 (U=3000이면 48 MB 배열 3개).

**bench/score_meeting.py `score` (85-132)**: 실행당 1회. 참조 XML 파싱 O(W_r), `tokens`가 단어마다 정규화기를 호출 (W_r + W_h회), 전역 DP를 두 번 실행 (90행 `word_errors`, 105행 `align`: 같은 입력), cpWER (DP 1회분), DER 4회 (가설 activity를 4번 재계산), `overlapped`는 bisect 후 15초 창을 훑으며 2·|dels| + W_r회 호출된다. 합계 DP 3회분이다. `ab_compare.py`는 arm마다 `score`를 부르고 (146행) 전사 churn용 DP를 한 번 더 돈다 (172행). 회의 하나에 DP 7회분이다.

**bench/score_asr.py**: 발화별 DP (작다, 합 O(Σ w²))와 세션별 DP (`session_errors`: 10분 세션의 글자 수 제곱, 수 MB)를 실행한다. 각 레코드의 참조/가설을 두 번 정규화한다 (116-119, 104-107).

**bench/run_asr.py**: `load_items`가 표본 전체를 먼저 디코드해 리스트로 보유한다 (O(Σ 발화 길이) RAM). ESB / VoxPopuli는 pick이 있는 parquet 파일의 audio 열 전체를 읽는다 (84, 109행). `sessions`는 약 600초 단위로 묶고, 세션마다 Vad -> LanguageId -> Stt를 직접 호출한다 (runner의 prefetch, gc freeze 없음). `assign`의 `owner`는 단어마다 발화 구간을 선형 탐색한다 (O(W·U), 세션당 수십 ms). 재개는 id 집합 기준이며 세션 단위이다. quick suite의 run_asr 항목은 모두 세션 1개이다.

**A/B harness**: `ab_suite.ps1`은 arm 하나의 항목을 순서대로, 항목마다 새 프로세스 (`ab_run.py`)로 실행한다. 항목마다 프로세스 시작 + import (자체 시간 6.45 s) + 모델 load가 반복되지만 이는 측정 대상 자체이다 (항목별 peak RAM / CUDA, cold load). `ab_run.py`의 `wall_sec`은 numpy, torch import 뒤에 시작한다 (311행). child 추적 스레드는 5 ms마다 전체 프로세스 snapshot을 훑는다 (228-237). 재개 규칙은 `.perf.json`의 exit 0뿐이다. `ab_compare.py`는 정규화기 load 1회, 집합별 `per_utterance` 2회, 회의별 `score` 2회, JSON flatten diff O(잎 수)이다.

**tests**: `def test_` 868개 (47개 파일), parametrize로 약 1250개이다. `tests/synth.py`의 대화 합성은 캐시가 없다: `natural_conversation` 1회가 sin 약 850만 회 (화자별 고조파 23/19/13개 x 26.1초), `two_speaker_conversation`이 약 500만 회이며 각각 약 42회, 25회 이상 호출된다. 30초 model-free 파이프라인 전체 실행이 약 37회 (e2e 24, gc_freeze 5, child_stage 6, cli 2)이고 실제 child 프로세스 6개, transformers를 import하는 새 프로세스 3개 (test_tfimport)가 순차로 돈다. `scr_test.ps1`은 매번 scratch를 지우고 풀어 pyc와 pytest rewrite 캐시를 다시 만든다. 병렬 실행은 없다.

초선형 항은 `align`의 O(W_r·W_h) 하나뿐이며 (회의 채점에서 DP 7회분), 나머지는 선형 중복이다. 개발 루프의 실제 시간은 항목당 고정비와 테스트의 반복 합성/반복 파이프라인에 있다.

**[FTS] 파인튜닝 스크립트**

**FTS: fine-tune / 평가 / 데이터 준비 스크립트의 알고리즘 분석**

변수: K = clip 수, H = 오디오 시간, P = optimizer step, B = batch, A = accum, E = epoch, M = tar member 수, Sp = 화자 수, Dmax = 한 화자의 최대 clip 수. 이 단위는 파이프라인의 quick suite에 들어가지 않으므로 impact는 각 스크립트 실행 시간과 RAM 기준으로 매겼다. 저장소의 ops/, bench/, docs/ 에는 학습 처리량 로그(audio_x_realtime, steps/s)가 없어서 모든 이득은 정적 추정이거나 측정 필요이다.

**whisper_lora.py** `Clips.__init__`(78-97)는 manifest를 읽고 clip마다 느린 `WhisperTokenizer.encode`를 한 번 부른다: O(K), 시작과 `--resume`마다 반복한다. `pack`(100-126)은 언어별 shuffle 뒤 greedy로 8-30 s window를 만든다: O(K), epoch마다 1회(epoch 0은 267행과 381행에서 2회). `WindowSet.__getitem__`(136-153)은 window마다 mp3를 전부 다시 decode하고 30 s log-mel을 다시 만든다. epoch마다 packing이 달라 window feature는 cache할 수 없고, 비용은 worker 4개의 CPU에만 실린다. 학습 루프(380-432)는 micro-batch마다 forward(bf16 autocast, sdpa, encoder 32층 + decoder 32층 전부 gradient checkpointing) + backward를 돈다. encoder 입력이 항상 3000 frame이므로 step 비용은 token 길이와 거의 무관하게 O(B·A)이고 GPU에 묶인다. `evaluate`(354-369)는 호출마다 DataLoader를 새로 만들고(Windows spawn) 고정된 dev window 120개를 다시 decode한다. 호출 횟수는 P/eval_every + 2이다. `save_ckpt`(323-340)는 adapter 47.2 M 파라미터(약 189 MB) + AdamW 상태(약 378 MB)를 쓰고 `--sync-cmd`를 동기로 기다린다.

**lora.py** `LoRALinear.forward`(42-45)는 base linear + rank-r 행렬곱 두 번이다. 입력을 fp32로 올리지만 autocast 안에서는 matmul이 다시 bf16으로 내리므로 그 cast는 죽은 일이다. `merge`(107-121)는 384개 층에 대해 O(out·in)이다.

**whisper_eval.py** clip을 하나씩 파이프라인 decoder(`stt_models.Whisper.transcribe`, beam 5, temperature fallback)로 푼다: O(K)의 직렬 GPU 작업이다. 결과는 끝에서만 쓰므로(166) 중단되면 전부 잃는다. bootstrap(metrics.py 216-251)은 이미 vectorize되어 있다.

**ecapa_embed.py** chunk(2000 clip) 단위로 thread pool decode를 하고 그 다음에 길이별 정확 batch(padding 없음)로 GPU encode를 한다. 두 단계가 겹치지 않고 번갈아 돈다. O(K).

**ecapa_finetune.py** `Batches`(122-151)가 class -> 화자 -> clip 순으로 표집하고, `CropSet`(96-113)이 step마다 mp3를 전부 decode한 뒤 crop한다(총 P·B회 decode, cache 없음). step은 fbank 1회 + 학생 forward/backward + (kd > 0이면) 교사 forward이다. dev 평가(`score` 267-279)는 eval_every마다 dev 전체를 fp32로 다시 돈다. dev와 test 파형은 학습 전에 전부 decode해서 RAM에 둔다(255-256).

**ecapa_head.py** 저장된 embedding 위의 head 학습: step당 O(batch·D), 전체가 초 단위이다. `cluster_bootstrap`(178-191)은 1000회 Python 루프이다.

**cv_prepare.py / cv_accent_subset.py** tar.gz를 stream으로 최대 3회 전부 읽는다(TSV, `--partial`의 present scan, 추출). 각 pass는 압축 크기에 선형이고(수십 GB) gzip 때문에 건너뛸 수 없다. 초선형 항: `round_robin`(102-119)은 깊이마다 모든 화자를 훑으므로 O(Sp·Dmax)이다. cv_prepare는 cap 적용 전의 pool 전체에 이를 돌린다. Python 3.12의 `tarfile`은 stream 모드에서도 `members`에 TarInfo를 쌓아서 RAM이 O(M)으로 는다.

**accent_norms.py** 화자마다 clip decode -> Silero VAD -> Prosody stage: O(화자 수 × 화자 오디오), multiprocessing Pool로 돈다. `_accent_label`(72-75)이 record마다 `sys.path.insert(0, ...)`를 실행해서 sys.path가 O(K)로 길어지고, 이것이 spawn되는 worker에 그대로 넘어간다. `speaker_features`는 화자마다 `Vad()`를 새로 만들어 Silero를 다시 load한다.

**비용 집중.** Whisper LoRA는 GPU step(encoder 30 s 고정 + checkpoint 재계산)에, whisper_eval은 clip당 encoder + beam search에, ECAPA 계열은 GPU forward에, cv_* 는 gzip inflate와 tarfile의 Python 루프에 비용이 모인다. finetune 스크립트를 덮는 동등성 테스트는 tests/test_accent_labels.py 외에는 없다.

### 6.13.2 후보 요약표

| ID | 제목 | 상태 | 영향 | 정확성 | 공수 | 우선순위 | 기대 효과 |
|---|---|---|---|---|---|---|---|
| DEV-01 | tests/synth.py의 대화 합성을 프로세스 단위로 캐시한다 (호출마다 복사본 반환) | 채택 후보(검증 미완) | A | E0 | XS | P0 | 정적 추정: natural 1회 0.15-0.3 s x 약 41회 생략 + two_speaker 약 0.1 s x 24회 이상 생략 = 테스트 전체에서 약 8-14 s (MSI 135 s의 6-10 %). 복사 비용은 1.9 MB memcpy x 약… |
| DEV-03 | ab_suite 재시작 시 run_asr 항목이 이어 돌면서 wall과 peak가 나머지 세션만의 값으로 기록된다 | 채택 후보(검증 미완) | A | E0 | XS | P0 | 시간 이득이 아니라 측정의 신뢰도이다. full suite (R152, 미완)에서 재시작 한 번이 항목 하나의 wall을 최대 (세션 수-1)/세션 수만큼 줄여 보이게 하는 오류를 없앤다. quick suite는 항목당 세션 1개라 창이 매우 좁다. |
| FTS-01 | accent_norms._accent_label이 record마다 sys.path.insert(0, ...)를 실행해 sys.path가 수만-수십만 항목으로 불… | 채택 후보(검증 미완) | A | E0 | XS | P0 | 측정 필요. 정적 추정: record 15만 개이면 sys.path가 15만 항목이 되고, 새 최상위 import 하나마다 15만 × stat(Windows에서 약 5-30 µs) = 0.8-4.5 s가 든다. worker 하나가 최상위 모듈을 수백… |
| DEV-02 | MSI 테스트 게이트에 pytest-xdist (MIT) 를 `--dist loadfile`로 도입한다 | 채택 후보(검증 미완) | A | E0 | S | P0 | 측정 필요. 하한은 가장 큰 그룹 (CUDA 묶음: test_stt 122 + test_stt_router 78 + test_speaker_stt 22개 함수)의 단독 시간이다. `--durations`로 파일별 합을 먼저 재야 한다. worker마… |
| DEV-04 | load_esb / load_voxpopuli가 표본 50개를 위해 parquet 파일의 audio 열 전체를 읽는다 | 채택 후보(검증 미완) | A | E0 | S | P0 | peak가 shard 크기에서 row group 하나 크기로 줄어든다. 절대값은 측정 필요 (shard 수백 MB 추정; 1380 MB 차이 중 몇 MB가 여기서 오는지 미확인). 무작위 pick은 대부분의 group에 닿으므로 I/O 시간 이득은 … |
| DEV-05 | ab_run이 프로세스 시작 기준 wall을 함께 기록하고 torch 선행 import 없이도 돌 수 있게 한다 | 채택 후보(검증 미완) | A | E0 | S | P0 | import / 시작 단계를 건드리는 변경마다 별도 cli_wall 확인 (약 690 s)이 quick suite 한 번으로 대체되고, 6개 항목 모두에서 fresh-process wall이 나온다. 정적 산술이다. |
| FTS-03 | gradient checkpointing이 encoder와 decoder 64층 전부에 고정이다: 메모리가 큰 cloud GPU용 `--grad-ckpt {al… | 채택 후보(검증 미완) | A | E1 | S | P0 | 측정 필요. 정적 추정: `none`은 step의 최대 약 25 %(4F -> 3F), `encoder`는 decoder forward 몫인 약 3-4 %이다. `none`은 sample당 encoder activation이 수 GB라서 batch … |
| FTS-24 | [E3, 궤적 변경] window 목표 길이가 uniform(8, 30) s라서 30 s 고정 encoder pass의 약 40-45 %가 padding이다 | 채택 후보(검증 미완) | A | E3 | M | P1 | min_window 24이면 평균 약 24.5 s로 step당 오디오가 약 1.4-1.5배가 되고 epoch당 GPU 시간이 그만큼 준다(정적 추정). 정확도 영향은 모른다. |
| DEV-07 | test_tfimport의 실제 transformers 왕복 검사에서 'off' 프로세스를 'stored'와 동시에 띄운다 | 채택 후보(검증 미완) | B | E0 | XS | P1 | 프로세스 하나의 시간 (transformers import 3.27 s [§6-14] + 구조 계산)만큼, MSI에서 약 4-8 s (135 s의 3-6 %). 측정 필요. |
| DEV-08 | scr_test.ps1: pyc와 pytest rewrite 캐시를 scratch 밖에 유지하고 --durations를 남긴다 | 채택 후보(검증 미완) | B | E0 | XS | P1 | 측정 필요. 정적 추정으로 컴파일 + rewrite 약 2-5 s가 게이트마다 줄어든다. durations 기록은 DEV-01, 02, 06, 07의 측정 기반이 된다. |
| DEV-10 | score_meeting.score가 같은 R 대 H 정렬을 두 번 계산한다 | 채택 후보(검증 미완) | B | E0 | XS | P1 | `score`의 DP 3회분 중 1회 (약 1/3)를 없앤다. W 약 1만인 회의에서 약 1 s, full suite 비교 (회의 6개 x 2 arm)에서 수 초이다. quick 회의에서는 수십 ms이다. 측정 필요. |
| DEV-11 | 회의 채점의 단어별 정규화기 호출을 memo하고 두 arm이 참조 토큰을 공유한다 | 채택 후보(검증 미완) | B | E1 | XS | P1 | 측정 필요 (단어 1개 호출 비용 미측정; 정적으로 수십 µs). W 약 1만 회의에서 호출 약 4만 회 (2 arm)가 고유 텍스트 수로 줄어든다. 회의당 약 1-2 s를 기대한다. |
| DEV-12 | run_asr의 STT 단계에 runner의 gc freeze를 적용한다 (open lead 19) | 채택 후보(검증 미완) | B | E0 | XS | P1 | 측정 필요. 회의에서 freeze 뒤 STT 구간 GC가 0.29 s이다 [TIME BUDGET]. run_asr 세션의 freeze 전 GC 시간은 재지 않았다 (`gc_meas.ps1`로 측정). 세션당 0.x s 수준을 기대한다. |
| FTS-04 | LoRALinear.forward의 fp32 올림 cast는 autocast 안에서 곧바로 bf16으로 되돌려지는 죽은 일이다 | 채택 후보(검증 미완) | B | E1 | XS | P1 | 측정 필요. 정적 추정: encoder만 sample당 forward 한 번에 약 3.3 GB의 메모리 쓰기 + 모듈당 kernel 2개가 줄고, 재계산과 backward까지 약 3배이다. step의 2-5 % 수준으로 본다. fc2 입력의 fp32… |
| FTS-11 | cv_prepare.round_robin이 깊이마다 모든 화자를 훑는다: O(Sp × Dmax) | 채택 후보(검증 미완) | B | E0 | XS | P1 | Sp × Dmax 항이 없어진다. 예: 8만 화자 × 3만 깊이 = 2.4 × 10^9 반복 × 약 50 ns = 약 2분. 작은 언어에서는 0에 가깝다. 측정 필요. |
| FTS-12 | stream 모드의 tarfile이 지나간 모든 member의 TarInfo를 쌓는다(Python 3.12): 큰 archive에서 RAM이 GB 단위로 는다 | 채택 후보(검증 미완) | B | E0 | XS | P1 | 측정 필요. 정적 추정: M × 약 0.5-1 kB이므로 M = 150-240만(English)에서 약 1-2 GB이다. 작은 언어에서는 수십 MB이다. |
| FTS-14 | ecapa_finetune이 test 파형 전체를 학습 전에 decode해서 학습 내내 RAM에 둔다 | 채택 후보(검증 미완) | B | E0 | XS | P1 | 측정 필요. 정적 추정: 9,600 clip × 평균 5 s × 64 kB/s = 약 3 GB의 학습 중 RAM이다(실제 clip 수는 data 폴더의 stats.json에 있다). 첫 step까지의 시간도 그 decode만큼 줄지만 총 시간은 같다. |
| FTS-15 | accent_norms: 화자마다 Vad()를 새로 만들어 Silero를 다시 load하고, worker마다 Prosody thread 4개가 겹친다 | 채택 후보(검증 미완) | B | E1 | XS | P1 | 측정 필요. (화자 수 - worker 수) × `load_silero_vad()` 시간에 과다 thread 해소분이 더해진다. 화자 1,900명에서 load가 0.1-0.3 s이면 CPU 3-10분이다. |
| FTS-16 | tarfile stream의 읽기 block이 10 kB 기본값이다: 수십 GB pass에서 Python 루프와 os.read가 수백만 번 돈다 | 채택 후보(검증 미완) | B | E0 | XS | P1 | 측정 필요. 정적 추정으로 pass 시간의 10-25 %이다(block 수가 1/6-1/25로 줄고, member당 복사가 조금 는다). |
| DEV-06 | model-free 파이프라인 전체 실행 약 37회 중 같은 입력/같은 구성의 실행을 재사용한다 | 채택 후보(검증 미완) | B | E1 | S | P1 | 측정 필요. laptop profile (2분에 약 2 s)로 30초 실행 1회 약 0.4-0.5 s라면 (1)+(2)로 약 1.5-2.5 s, (3)까지 하면 약 4 s를 더 줄인다. |
| DEV-09 | align의 행 kernel을 int32 + uint8 코드 + out= 버퍼로 바꾼다 (같은 정수 연산) | 채택 후보(검증 미완) | B | E1 | S | P1 | 측정 필요. 메모리 이동이 절반 이하로 줄어 큰 스트림 (W 약 1만)에서 약 1.5-2.5배를 기대한다. full suite 비교 (회의 6개 x DP 7회분)에서 수 초에서 십수 초이다. quick 회의 (W 약 900)에서는 수십 ms이다. |
| DEV-13 | ab_suite에 두 arm을 항목별로 교대 실행하는 모드를 넣는다 (6개 항목 전체) | 채택 후보(검증 미완) | B | E0 | S | P1 | 초 단위 이득이 아니다. 같은 검사를 유지하면서 drift (9-10 %)가 항목 차이에서 상쇄되어 1-2 % 변경의 판정에 필요한 반복이 줄어든다. 대신 판정마다 base를 다시 돌린다 (round당 +약 307 s). 실효는 측정 필요. |
| FTS-02 | whisper_eval은 결과를 끝에서만 쓰므로 중단되면 그때까지의 decode를 전부 잃는다: 행 단위 append와 resume | 채택 후보(검증 미완) | B | E1 | S | P1 | 중단 한 번당 이미 끝낸 clip 수 × clip당 decode 시간(encoder 약 0.25 s + beam step 17 ms × token 수)을 다시 쓰지 않는다. 중단이 없으면 0이다. 중단 빈도는 MSI 작업 로그로 확인해야 한다. |
| FTS-06 | whisper_lora.evaluate가 호출마다 worker를 spawn하고 고정 dev window 120개를 다시 decode한다. 마지막 평가는 같은 가… | 채택 후보(검증 미완) | B | E0 | S | P1 | 평가 한 번당 worker 시작(torch import 약 2.1 s + transformers import 약 3 s, registry의 import 수치) + 첫 batch 대기 = 약 5-10 s의 GPU 유휴가 없어진다. 횟수는 P/eval_… |
| FTS-07 | 중단 신호는 optimizer step 뒤, 평가 뒤에만 확인되고 Windows의 강제 종료는 잡지 못한다: 최대 ckpt_every step의 학습을 다시 해… | 채택 후보(검증 미완) | B | E0 | S | P1 | 강제 종료 한 번당 평균 ckpt_every/2 = 100 step의 재계산이 없어진다(MSI에서 step 하나는 window 16개의 forward/backward). Spot의 30 s 예고 안에 평가(window 120개)를 기다리지 않게 된다… |
| FTS-08 | checkpoint 뒤의 --sync-cmd가 학습 루프를 막는다(약 566 MB 업로드 동안 GPU 유휴) | 채택 후보(검증 미완) | B | E0 | S | P1 | 주기 checkpoint 수 × sync 시간이다. sync 시간은 train.log의 `checkpoint ...` 줄과 `sync rc` 줄의 시각 차이로 바로 읽을 수 있다(MSI와 GCP 로그, 저장소에는 없음). 측정 필요. |
| FTS-09 | 시작과 resume마다 모든 clip을 느린 WhisperTokenizer로 다시 token화한다(모델을 GPU에 올린 뒤) | 채택 후보(검증 미완) | B | E0 | S | P1 | K × clip당 encode 시간이다. 300 h cap(약 20만 clip)에서 clip당 0.2-1 ms로 잡으면 시작마다 40-200 s이다. 측정 필요: `Clips` 생성 전후에 timer를 둔다. |
| FTS-10 | ecapa_embed: chunk의 mp3 decode와 GPU encode가 번갈아 돌아 서로를 기다린다 | 채택 후보(검증 미완) | B | E0 | S | P1 | split마다 약 min(decode_s, encode_s)이다. 두 값은 MSI의 `<out>/<locale>/info.json`에 이미 있다(저장소에는 없음). 측정 필요. |
| FTS-13 | cv_prepare가 TSV 원문과 validated 전체 행 dict를 추출 pass가 끝날 때까지 들고 있다 | 채택 후보(검증 미완) | B | E0 | S | P1 | 측정 필요. 확실한 몫은 TSV 원문이다(문자열 안에 Latin-1 밖 문자가 있으면 문자당 2-4 B: English validated.tsv는 수백 MB -> 0.5-2 GB). 여기에 걸러진 행의 dict와 안 쓰는 열의 문자열이 더해진다. |
| DEV-14 | run_asr가 단계별 (vad / language_id / stt) 시간을 남기지 않는다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 실행 시간 이득은 없다. run_asr 경로 변경마다 따로 돌리던 phases job (항목당 41-59 s 이상)을 quick suite 결과로 대체할 수 있다. |
| DEV-15 | suite 시작 시 arm의 소스를 timer 밖에서 미리 컴파일한다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 측정 필요. 정적 추정으로 새 arm 첫 항목에서 약 0.5-1.5 s의 비제품 시간이 빠진다. 0.3-0.7 s 변경을 판정하는 회의 항목의 편향 하나가 없어진다. |
| DEV-16 | ab_compare의 전사 churn: 두 전사가 같으면 DP를 건너뛴다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | analyze 항목마다 DP 1회분이다. 회의 (W 약 1만)에서 약 1 s와 100 MB의 일시 메모리, quick 회의에서는 수십 ms이다. |
| DEV-17 | run_asr 재개: 잘린 마지막 줄이 있으면 JSONDecodeError로 죽거나 레코드가 붙어 깨진다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 시간 이득은 없다. 수 시간짜리 벤치 (Tamil FLEURS 약 6.5 h/side [R151])가 중단 뒤 재개에 실패해 처음부터 다시 도는 경우를 막는다. 발생 확률은 낮다 (쓰기 창이 짧다). |
| DEV-18 | ab_run의 child 추적 스레드가 5 ms마다 전체 프로세스 snapshot을 Python 루프로 훑는다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 측정 필요. 정적 추정으로 snapshot 한 번이 0.3-0.5 ms의 Python / ctypes 시간이면 최대 10초 동안 코어 하나의 6-10 %이고, 주 스레드에 주는 지연은 0.1 s 안팎 이하이다. harness가 child 있는 arm… |
| DEV-19 | score_meeting.score의 작은 중복: overlapped 합을 두 번 계산하고 DER 4회가 가설 activity를 다시 만든다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | W 약 1만 회의에서 overlapped 호출이 약 1.2만 회에서 1만 회로 줄고 DER activity 구성이 8회에서 4회로 준다. 합계 약 0.05-0.2 s / 회의 (정적 추정)이다. |
| DEV-20 | score_asr가 각 레코드를 두 번 정규화한다 (발화별 + 세션별), ab_compare는 같은 참조를 arm마다 다시 정규화한다 | 채택 후보(검증 미완) | C | E1 | XS | P2 | 정규화 호출이 score_file에서 4U -> 2U, ab_compare에서 4U -> 3U (가설이 같으면 2U)로 준다. 영어 300발화 집합에서 0.1 s 안팎, full suite 전체에서 수 초 이하이다 (정적 추정). |
| FTS-18 | ecapa_finetune: 어떤 step도 원본을 넘지 못한 경우 test set을 같은 가중치로 두 번 채점한다. dev fbank도 평가마다 다시 계산한다 | 채택 후보(검증 미완) | C | E1 | XS | P2 | 개선이 없던 실행에서 test 통과 한 번(최대 9,600 clip)이 줄어든다. dev feature 재계산은 평가 시간의 작은 몫이다. 둘 다 측정 필요. |
| FTS-19 | lora_export --check가 fp32 base를 한 번 더 읽어 다시 merge한다. 가중치 직접 비교가 더 싸고 더 강하다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | export 한 번당 fp32 base load + merge + cast를 약 5-15 s 줄인다(측정 필요). export 자체가 드물어서 C이다. |
| FTS-21 | accent_label이 같은 accents 문자열에 대해 행마다 정규화와 정규식을 다시 돌린다. ecapa_finetune은 train split을 두 번 읽… | 채택 후보(검증 미완) | C | E0 | XS | P2 | 행 수 × 약 2-15 µs이다. validated 180만 행이면 4-25 s이고 그 외에는 1 s 미만이다. 수십 분짜리 pass에 비하면 작다. |
| DEV-21 | run_asr의 작은 비용: float32 재복사, 단어별 선형 owner 탐색, 표본 전체의 상주 | 채택 후보(검증 미완) | C | E1 | S | P2 | (1) 세션당 복사 38 MB 1회 제거, (2) 세션당 십수 ms, (3) 표본이 큰 벤치에서만 RAM이 세션 하나 크기로 줄어든다. quick suite에서는 모두 미미하다. |
| FTS-17 | 같은 archive를 cv_prepare와 cv_accent_subset(및 --eval-from 재실행)이 각각 전부 다시 훑는다 | 채택 후보(검증 미완) | C | E0 | S | P2 | 겹침이 전부이면 archive pass 하나가 통째로 없어진다(시간은 MSI 로그의 `clips written ... in N s` 줄에 있다). 겹침이 일부이면 pass가 그만큼 일찍 끝날 수 있다. 측정 필요. |
| FTS-20 | whisper_lora의 resume은 중단 없는 실행을 재현하지 못한다(window seed에 pos, torch RNG 미저장). epoch 경계의 남은 g… | 채택 후보(검증 미완) | C | E0 | S | P2 | 속도 이득은 없다. 결정성(aspect 5)이 개선되어 resume한 실행이 중단 없는 실행과 같은 window와 mask를 본다. |
| FTS-23 | Clips.items가 clip마다 Python int list를 들고 있고, DataLoader를 만들 때마다 worker로 pickle된다 | 채택 후보(검증 미완) | C | E0 | S | P2 | 측정 필요. 정적 추정으로 20만 clip에서 프로세스당 약 150-250 MB -> 약 30 MB이고 worker 4개에 곱해진다. pickle 시간도 준다. 작은 언어에서는 무의미하다. |
| FTS-05 | whisper_eval이 채점하는 merge 모델(fp16 base에 merge)과 lora_export가 내보내는 모델(fp32 base에 merge 후 fp… | 채택 후보(검증 미완) | C | E3 | S | P3 | 속도 이득은 없다. 채택 판정이 실제 배포 가중치의 점수가 된다. 정적 추정으로 delta가 0이 아닌 가중치의 약 1/4이 fp16 1 ulp 차이가 난다. 측정 필요: 다른 원소 수와 test set에서 hyp가 달라지는 clip 수. |
| FTS-22 | 학습과 추출 루프의 step별 host 동기화와 반복 복사(.item(), .cpu(), 재업로드, Python bootstrap 루프) | 채택 후보(검증 미완) | C | E2 | S | P3 | 각각 ms에서 초 단위이다. GPU에 묶인 루프라서 `.item()` 제거로 step이 빨라지지는 않을 것으로 본다. 측정 필요. |

상태별: 채택 후보(검증 미완) 45 (합계 45)

### 6.13.3 채택 후보 상세 (영향 S · A · B)

#### DEV-01 · tests/synth.py의 대화 합성을 프로세스 단위로 캐시한다 (호출마다 복사본 반환)
- **등급**: 영향 A · 정확성 E0 · 공수 XS · 우선순위 P0 · 분류 caching · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `tests/synth.py:52-90; tests/synth.py:121-158; tests/test_e2e_model_free.py:46,53,121,140,199,241,293; tests/test_child_stage.py:30,119,160; tests/test_gc_freeze.py:59; tests/test_audio_quality.py:146-358`
- **현재 동작**: `natural_conversation()`과 `two_speaker_conversation()`은 호출마다 `render`를 다시 실행한다. natural은 `for k in range(1, n_harm + 1): sig += np.sin(k * phase) / k`가 화자 A 23개 (흥분 turn 19개), B 13개 고조파로 26.1초를 합성해 float64 sin 약 850만 회 + 공명기 `lfilter` 3회/turn이고, two_speaker는 12개 고조파로 약 500만 회이다. 실행 기준 호출 수는 natural 약 42회 (e2e 23, child_stage 10, gc_freeze 5, cli 1, media 2, prosody 1), two_speaker 25회 이상 (audio_quality 14, vad 7 이상, prosody, stt)이다. 시드가 고정 (`render(seed=0)`)이라 결과는 매번 같은 바이트이다.
- **제안**: synth.py에 `@functools.lru_cache(maxsize=1)`를 붙인 내부 함수 `_natural()` / `_two_speaker()`가 (audio, turns, dur)를 한 번 만든다. 공개 함수는 `audio.copy()`와 `[dataclasses.replace(t) for t in turns]`를 돌려준다 (호출자가 배열이나 turn을 고쳐도 캐시가 오염되지 않는다). 인자 없는 두 함수만 대상으로 하고 `render` 직접 호출부는 그대로 둔다.
- **기대 효과**: 정적 추정: natural 1회 0.15-0.3 s x 약 41회 생략 + two_speaker 약 0.1 s x 24회 이상 생략 = 테스트 전체에서 약 8-14 s (MSI 135 s의 6-10 %). 복사 비용은 1.9 MB memcpy x 약 67회로 무시할 수 있다. 실제 값은 측정 필요 (`pytest --durations`). (근거 유형: 정적 추정)
- **무손실 근거**: 같은 시드의 같은 연산 결과를 재사용한다. 반환 배열은 재계산한 것과 바이트가 같고 복사본이므로 테스트 간 공유 상태가 생기지 않는다.
- **잃을 수 있는 것**: xdist를 쓰면 worker마다 캐시가 따로 생긴다 (정확성 영향 없음). 프로세스당 상주 메모리 +약 4 MB.
- **검증 방법**: test_speed_equivalence.py 방식으로 캐시 경로와 `render` 직접 호출 결과의 `tobytes()` 동일성, 반환 배열을 고친 뒤 재호출해도 원본이 유지되는지 검사한다. 전후 `pytest --durations=40` 비교.
- **선행 기록**: 없음

#### DEV-03 · ab_suite 재시작 시 run_asr 항목이 이어 돌면서 wall과 peak가 나머지 세션만의 값으로 기록된다
- **등급**: 영향 A · 정확성 E0 · 공수 XS · 우선순위 P0 · 분류 correctness-bug · 분석가 신뢰도 high · **검증 미완**
- **위치**: `ops/msi/tests/opt/ab_suite.ps1:83-87,92,99; bench/run_asr.py:281-289; ops/msi/tests/opt/ab_run.py:311,329-337`
- **현재 동작**: ab_suite는 `.perf.json`이 exit 0인 항목만 건너뛰고 (84-87행), 그 밖에는 같은 `-o $o\$name.jsonl`로 다시 실행한다. run_asr는 기존 출력의 id를 `done`으로 읽어 끝난 세션을 건너뛴다 (`if all(g[0] in done for g in group): continue`). ab_run의 `wall_sec`과 peak RAM / CUDA는 그 프로세스만 잰다. 따라서 재부팅이나 실패로 중간에 끊긴 다중 세션 항목 (full suite의 limit 100-300 집합: 2-5 세션)은 남은 세션의 시간만 기록되고 표시가 없다. ab_compare의 Cost 표와 speed-up이 조용히 틀린다.
- **제안**: ab_suite.ps1에서 run_asr 항목을 시작하기 전 (perf가 없거나 exit != 0일 때) `Remove-Item "$o\$name.jsonl"`로 부분 출력을 지워 항목 전체를 다시 재게 한다. 또는 ab_run이 시작 시 출력 파일의 존재를 `"resumed": true`로 perf에 남기고 ab_compare가 그 항목을 Cost 합계에서 빼고 NOT MET로 표시한다. 앞의 방법이 단순하고 출력도 같다.
- **기대 효과**: 시간 이득이 아니라 측정의 신뢰도이다. full suite (R152, 미완)에서 재시작 한 번이 항목 하나의 wall을 최대 (세션 수-1)/세션 수만큼 줄여 보이게 하는 오류를 없앤다. quick suite는 항목당 세션 1개라 창이 매우 좁다. (근거 유형: 정적 추정)
- **무손실 근거**: 출력 jsonl은 결정적이므로 처음부터 다시 돌려도 같은 레코드가 나온다. 바뀌는 것은 측정값의 범위뿐이다.
- **잃을 수 있는 것**: 끊긴 항목을 처음부터 다시 돌리는 시간 (최대 항목 하나의 wall)이 든다. 벤치 전용 스크립트의 재개 기능 (R151)은 run_asr 자체에 그대로 남는다.
- **검증 방법**: limit를 키운 2세션 항목을 세션 1 직후 강제 종료하고 ab_suite를 다시 돌려 perf의 wall이 끊기지 않은 실행과 같은 범위인지 확인한다.
- **선행 기록**: R148, R151, R152 (재개 기능은 채택됨; 이 측정 오류는 기록에 없다)

#### FTS-01 · accent_norms._accent_label이 record마다 sys.path.insert(0, ...)를 실행해 sys.path가 수만-수십만 항목으로 불어나고 spawn worker의 모든 import가 느려진다
- **등급**: 영향 A · 정확성 E0 · 공수 XS · 우선순위 P0 · 분류 correctness-bug · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `scripts/accent_norms.py:72-75; scripts/accent_norms.py:78-84; scripts/accent_norms.py:101-106; scripts/accent_norms.py:237-240; scripts/accent_norms.py:289-292`
- **현재 동작**: `_accent_label`은 호출마다 `sys.path.insert(0, str(Path(__file__).resolve().parent / 'finetune'))`와 `from ecapa_head import accent_label`을 실행한다. `pick_speakers`는 accents가 채워진 record마다 이를 부르므로(--raw-labels가 아닐 때) sys.path 앞에 같은 폴더가 record 수만큼 쌓인다. 그 뒤 `Pool(args.workers)`가 만들어지는데, Windows spawn은 부모의 sys.path를 자식에 넘기므로 worker의 최상위 import 하나하나(numpy, scipy, torch, silero, audioanalizer ...)가 중복 항목 전부에 대해 FileFinder.find_spec(항목당 디렉터리 stat 1회)을 거친다. `Path(__file__).resolve()`도 record마다 돈다.
- **제안**: 모듈 수준에서 한 번만 path를 넣고 한 번만 import한다. 즉 `_FT = str(Path(__file__).resolve().parent / 'finetune')`를 `if _FT not in sys.path`일 때만 insert하고, `accent_label`과 `accent_labels`를 지연 import하는 함수 하나에 `functools.lru_cache`를 붙인다. `norms_table`(209행)의 `set(_accent_labels(loc))`도 locale당 한 번만 만든다. 반환값과 호출 순서는 그대로이다.
- **기대 효과**: 측정 필요. 정적 추정: record 15만 개이면 sys.path가 15만 항목이 되고, 새 최상위 import 하나마다 15만 × stat(Windows에서 약 5-30 µs) = 0.8-4.5 s가 든다. worker 하나가 최상위 모듈을 수백 개 import하므로 worker 시작이 분 단위로 늘 수 있다. resolve() 15만 회도 수 초이다. `len(sys.path)`와 worker의 `-X importtime`으로 확인한다. (근거 유형: 측정 필요)
- **무손실 근거**: 같은 함수 `ecapa_head.accent_label`을 같은 인자로 부른다. sys.path 조작과 import 횟수만 줄어든다.
- **잃을 수 있는 것**: 없음. 중복 항목은 모두 같은 폴더라서 import 해석 순서는 변하지 않는다.
- **검증 방법**: `pick_speakers` 뒤에 `len(sys.path)`가 시작 값 + 1 이하인지 확인하는 테스트를 넣는다. 같은 jsonl에 대해 label 결과가 변경 전과 같은지 본다. MSI에서 첫 화자 결과까지의 시간을 변경 전후로 잰다.
- **선행 기록**: 없음

#### DEV-02 · MSI 테스트 게이트에 pytest-xdist (MIT) 를 `--dist loadfile`로 도입한다
- **등급**: 영향 A · 정확성 E0 · 공수 S · 우선순위 P0 · 분류 dev-loop · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `ops/msi/tests/opt/scr_test.ps1:18; pyproject.toml:69-73,88-90; tests/conftest.py:20-32`
- **현재 동작**: `scr_test.ps1`은 `python -m pytest -q -p no:cacheprovider tests`를 단일 프로세스로 실행한다 (n20: 1250 passed, 135 s [§1.2]). MSI는 논리 CPU 12개이고 게이트 job은 큐에서 혼자 돈다. 테스트 사이의 전역 상태 (os.environ 복원, `gc.freeze`, 모듈 monkeypatch, module-scope fixture)는 모두 프로세스 안에 있다.
- **제안**: dev extra에 `pytest-xdist` (MIT, 의존 execnet MIT)를 추가하고 scr_test.ps1에 `-n 4 --dist loadfile`을 준다 (파일 단위 배분이라 module-scope fixture와 모듈 monkeypatch가 한 worker에 남는다). CUDA를 쓰는 파일 (test_stt, test_speaker_stt, test_stt_router, test_diarization_pyannote, test_audio_events, test_ecapa)은 `xdist_group('cuda')` + `--dist loadgroup`으로 한 worker에 묶어 6 GB 카드에 CUDA context가 여러 개 생기지 않게 한다. 노트북에서는 기본 직렬을 유지한다 (가벼운 부하 원칙).
- **기대 효과**: 측정 필요. 하한은 가장 큰 그룹 (CUDA 묶음: test_stt 122 + test_stt_router 78 + test_speaker_stt 22개 함수)의 단독 시간이다. `--durations`로 파일별 합을 먼저 재야 한다. worker마다 torch import 2.1 s가 추가된다. (근거 유형: 측정 필요)
- **무손실 근거**: 테스트 코드와 단언은 그대로이고 실행 프로세스 배치만 바뀐다. 제품 코드는 건드리지 않는다.
- **잃을 수 있는 것**: 시간에 기대는 테스트 (test_front_imports.py:46의 `time.sleep(0.1)`, e2e의 `middle_ran.wait(10)`, test_vad의 스레드 수 parametrize)가 CPU 경합에서 흔들릴 수 있다. 기본 캐시 폴더 (`_pkgmap`, `_tfimport`)에 여러 worker가 동시에 쓰는 경우의 원자성은 확인하지 못했다. 새 개발 의존성 2개 (scripts/check_licenses.py 대상 여부 확인 필요).
- **검증 방법**: MSI에서 직렬과 `-n 4`를 3회씩 교대 실행해 통과 수 (1250 passed, 1 skipped)가 같고 flaky 0건인지 확인하고 wall을 비교한다. 게이트 파일은 직렬과 같은 조건 (exit 0)으로만 쓴다.
- **선행 기록**: R150 (테스트 수정 이력); 병렬 테스트는 registry에 없다

#### DEV-04 · load_esb / load_voxpopuli가 표본 50개를 위해 parquet 파일의 audio 열 전체를 읽는다
- **등급**: 영향 A · 정확성 E0 · 공수 S · 우선순위 P0 · 분류 memory-ram · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `bench/run_asr.py:74-87; bench/run_asr.py:99-112`
- **현재 동작**: pick이 하나라도 있는 파일마다 `pq.ParquetFile(files[fi]).read(columns=["id", "text", "audio"])`로 모든 행의 오디오 바이트를 Arrow 테이블로 올린 뒤 `table.slice(row, 1).to_pylist()`로 고른 행만 꺼낸다. 루프에서 `table`을 다시 대입하므로 새 파일을 읽는 동안 이전 테이블도 살아 있다. 이 읽기는 ab_run의 timer와 peak RAM 안에 있다. ls_other의 peak RAM은 4003 MB로 같은 Granite 경로인 fleurs_en_us 2623 MB보다 1380 MB 높은데, 원인은 확인되지 않았다 (가설: pyarrow + shard 전체; Whisper detection load도 후보).
- **제안**: `pf.metadata.row_group(g).num_rows`의 누적합으로 pick 행이 속한 row group을 구하고 `pf.read_row_group(g, columns=[...])`를 group 오름차순으로 읽어 group 안의 행을 오름차순으로 꺼낸다 (지금과 같은 yield 순서). group 처리 뒤 `del table`로 겹침을 없앤다. voxpopuli의 `raw_text` 열 전체 읽기 (101행)는 필터에 필요하므로 그대로 둔다.
- **기대 효과**: peak가 shard 크기에서 row group 하나 크기로 줄어든다. 절대값은 측정 필요 (shard 수백 MB 추정; 1380 MB 차이 중 몇 MB가 여기서 오는지 미확인). 무작위 pick은 대부분의 group에 닿으므로 I/O 시간 이득은 기대하지 않는다. (근거 유형: 측정 필요)
- **무손실 근거**: 같은 행의 같은 바이트를 같은 순서로 디코드한다. 읽는 단위만 파일에서 row group으로 바뀐다.
- **잃을 수 있는 것**: row group이 하나뿐인 파일이면 이득이 없다 (손해도 없다). ls_other의 peak RAM이 낮아지면 이전 arm의 perf와 RAM 비교 기준이 달라지므로 base도 같은 loader로 다시 재야 한다.
- **검증 방법**: `load_esb` 새/구 구현이 같은 (id, text, audio bytes) 열을 내는지 작은 합성 parquet (row group 3개)로 검사한다. MSI에서 `load_items` 직후의 PeakWorkingSetSize와 ls_other 항목의 `peak_rss_mb`를 전후 비교한다.
- **선행 기록**: 없음

#### DEV-05 · ab_run이 프로세스 시작 기준 wall을 함께 기록하고 torch 선행 import 없이도 돌 수 있게 한다
- **등급**: 영향 A · 정확성 E0 · 공수 S · 우선순위 P0 · 분류 dev-loop · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `ops/msi/tests/opt/ab_run.py:295-311,331-336; ops/msi/tests/opt/cli_wall.ps1:1-7,17,36-45`
- **현재 동작**: ab_run은 `import audioanalizer`, `import numpy`, `import torch`와 seed를 `t0 = time.perf_counter()` (311행) 앞에서 한다. 그래서 import 단계의 변화가 `wall_sec`에 보이지 않고 (new19의 이득이 이 artefact였다 [R9]), 이를 보려면 cli_wall job을 따로 돌린다: 3 round x 2 arm x (meet 약 80 s + mixde 약 35 s) = 약 690 s이며 항목은 2개뿐이다 (cli_wall.ps1:17).
- **제안**: ab_run.py 첫 줄에서 `T0 = time.perf_counter()`를 잡아 perf에 `wall_from_start_sec`을 추가하고, kernel32 `GetProcessTimes`의 생성 시각으로 `process_sec` (인터프리터 시작 포함)도 기록한다. 기존 `wall_sec`은 이력 비교용으로 그대로 둔다. `--no-preimport` 옵션에서는 torch를 미리 import하지 않고 (cli_wall.ps1:3-4와 같은 근거: torch generator는 프로세스마다 같은 기본 시드에서 시작), 끝에서 `sys.modules.get("torch")`로 CUDA peak를 읽는다.
- **기대 효과**: import / 시작 단계를 건드리는 변경마다 별도 cli_wall 확인 (약 690 s)이 quick suite 한 번으로 대체되고, 6개 항목 모두에서 fresh-process wall이 나온다. 정적 산술이다. (근거 유형: 로그에서 유도)
- **무손실 근거**: 기본 모드는 측정 필드만 늘어난다. `--no-preimport` 모드는 `torch.manual_seed(0)`을 빼므로 기본 모드와 출력이 같은지 한 번 확인해야 한다 (cli_wall의 출력 비교가 같은 조건에서 동일했다).
- **잃을 수 있는 것**: `--no-preimport`의 wall은 torch import 약 2 s를 포함하므로 기존 perf.json의 `wall_sec`과 직접 비교할 수 없다 (두 arm을 같은 모드로 재야 한다). seed되지 않은 torch 난수를 쓰는 경로가 있다면 두 모드의 출력이 다를 수 있다 (결정성은 유지).
- **검증 방법**: 같은 arm을 두 모드로 돌려 출력 JSON / JSONL이 동일한지 (volatile 필드 제외), `wall_from_start_sec - wall_sec`이 import 시간과 맞는지 확인한다.
- **선행 기록**: R9, R10, R149 (cli_wall.ps1 채택); 새 점은 quick suite 자체에 이 측정을 넣어 별도 job을 없애는 것이다

#### FTS-03 · gradient checkpointing이 encoder와 decoder 64층 전부에 고정이다: 메모리가 큰 cloud GPU용 `--grad-ckpt {all,encoder,none}` 선택
- **등급**: 영향 A · 정확성 E1 · 공수 S · 우선순위 P0 · 분류 gpu-inference · 분석가 신뢰도 low · **검증 미완**
- **위치**: `scripts/finetune/whisper_lora.py:246; scripts/finetune/whisper_lora.py:387-392`
- **현재 동작**: `model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})`가 장치와 무관하게 항상 켜져 있다. checkpoint된 층은 backward 때 forward를 한 번 더 계산하므로 step이 대략 F + F + 2F가 된다. 6 GB의 MSI에서는 필수이지만 docstring이 말하는 GCP A100(--batch 16)에서도 같은 비용을 낸다.
- **제안**: `--grad-ckpt` 인자를 추가하고 기본값을 all(현행)로 둔다. `encoder`는 enable 뒤에 `model.model.decoder.gradient_checkpointing = False`로 decoder만 끄고(decoder activation은 token 수에 비례해 작다), `none`은 enable을 건너뛴다. 6 GB 장치에서는 all이 아니면 거부한다.
- **기대 효과**: 측정 필요. 정적 추정: `none`은 step의 최대 약 25 %(4F -> 3F), `encoder`는 decoder forward 몫인 약 3-4 %이다. `none`은 sample당 encoder activation이 수 GB라서 batch 16이면 80 GB급에서만 가능할 것으로 보인다. (근거 유형: 측정 필요)
- **무손실 근거**: checkpoint(use_reentrant=False, preserve_rng_state 기본 True)는 같은 입력과 같은 RNG 상태로 같은 kernel을 다시 돌리므로 gradient가 비트 단위로 같을 것으로 기대한다. 한 step의 gradient 동일성 테스트로 증명해야 한다.
- **잃을 수 있는 것**: peak CUDA가 크게 늘어난다(aspect 4). 기본값 all을 유지하고 MSI에서는 금지하면 기존 실행은 변하지 않는다. transformers 5.22.2에서 module별 flag 이름이 `gradient_checkpointing`인지 확인이 필요하다. GPU kernel의 재실행 결정성도 확인이 필요하다.
- **검증 방법**: 작은 Whisper(tiny)에 LoRA를 넣고 같은 seed와 batch로 all / encoder / none의 `lora_a.grad`, `lora_b.grad`를 `torch.equal`로 비교한다. A100에서 step 시간과 `gpu_mem_gb`를 기록한다.
- **선행 기록**: 없음

#### FTS-24 · [E3, 궤적 변경] window 목표 길이가 uniform(8, 30) s라서 30 s 고정 encoder pass의 약 40-45 %가 padding이다
- **등급**: 영향 A · 정확성 E3 · 공수 M · 우선순위 P1 · 분류 config-ops · 분석가 신뢰도 low · **검증 미완**
- **위치**: `scripts/finetune/whisper_lora.py:100-126; scripts/finetune/whisper_lora.py:146-147; scripts/finetune/whisper_lora.py:200`
- **현재 동작**: `target = rng.uniform(min_window, WINDOW)`이고 window는 target을 넘기 직전에 닫힌다. 평균 오디오 길이는 약 16-19 s인데 encoder는 항상 3000 frame을 계산한다. 같은 오디오 양을 한 epoch 도는 데 필요한 step 수가 30 s를 꽉 채울 때의 약 1.5배이다.
- **제안**: `--min-window`를 올리거나(예: 20-24) 목표 길이 분포를 긴 쪽으로 기울이는 선택지를 A/B로만 검토한다. 이는 optimizer step 수와 길이 분포를 바꾸므로 다른 모델이 나온다. 기본값은 유지한다.
- **기대 효과**: min_window 24이면 평균 약 24.5 s로 step당 오디오가 약 1.4-1.5배가 되고 epoch당 GPU 시간이 그만큼 준다(정적 추정). 정확도 영향은 모른다. (근거 유형: 정적 추정)
- **무손실 근거**: 데이터 구성과 step 수가 바뀌어 학습된 가중치가 달라진다. 프로젝트의 better-or-equal 비교(FLEURS / CV test의 paired interval)로만 채택할 수 있다.
- **잃을 수 있는 것**: 파이프라인은 Whisper에 다양한 길이의 chunk를 넣으므로 짧은 window를 덜 보면 짧은 발화의 정확도가 떨어질 수 있다(aspect 2). epoch당 update 수가 줄어 같은 epoch 수에서 덜 학습된다.
- **검증 방법**: 한 언어에서 같은 오디오 예산으로 min_window 8과 24를 학습해 whisper_eval --compare와 FLEURS bench로 비교한다. step 시간과 audio_x_realtime을 기록한다.
- **선행 기록**: 없음

#### DEV-07 · test_tfimport의 실제 transformers 왕복 검사에서 'off' 프로세스를 'stored'와 동시에 띄운다
- **등급**: 영향 B · 정확성 E0 · 공수 XS · 우선순위 P1 · 분류 concurrency · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `tests/test_tfimport.py:193-217`
- **현재 동작**: `test_the_real_transformers_structure_round_trips`는 새 프로세스 3개 (`run("0")`, `run(None)`, `run(None)`)를 `subprocess.run`으로 순차 실행한다. 각 프로세스는 audioanalizer와 transformers를 import하고 `define_import_structure`를 models 트리 전체와 `__init__.py`에 대해 다시 계산한다. 'off'는 캐시를 쓰지 않고 읽지도 않으므로 'stored'와 독립이고, 'read'만 'stored' 뒤에 와야 한다. 노트북에는 transformers가 없어 skip된다.
- **제안**: `subprocess.Popen`으로 'off'와 'stored'를 동시에 시작하고 둘 다 `communicate()`한 뒤 'read'를 실행한다. 단언은 그대로 둔다 (`off['wrapped']` 거짓, 캐시 파일 2개, 구조 동일).
- **기대 효과**: 프로세스 하나의 시간 (transformers import 3.27 s [§6-14] + 구조 계산)만큼, MSI에서 약 4-8 s (135 s의 3-6 %). 측정 필요. (근거 유형: 정적 추정)
- **무손실 근거**: 세 프로세스의 입력과 환경은 그대로이다. 'off'는 `AUDIOANALIZER_TFIMPORT_CACHE=0`이라 캐시 폴더를 건드리지 않으므로 'stored'와의 순서가 결과에 들어가지 않는다.
- **잃을 수 있는 것**: 'off'가 캐시 폴더에 아무것도 쓰지 않는다는 전제가 깨지면 캐시 파일 수 단언 (== 2)이 흔들린다 (`_tfimport`의 off 경로를 확인해야 한다). 두 프로세스의 동시 import로 디스크 / CPU 경합이 있으나 12 CPU에서는 작다.
- **검증 방법**: MSI에서 이 테스트를 10회 반복해 통과와 시간 (--durations)을 직렬판과 비교한다.
- **선행 기록**: R150 (test_tfimport가 새 프로세스를 비교하게 된 경위)

#### DEV-08 · scr_test.ps1: pyc와 pytest rewrite 캐시를 scratch 밖에 유지하고 --durations를 남긴다
- **등급**: 영향 B · 정확성 E0 · 공수 XS · 우선순위 P1 · 분류 dev-loop · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `ops/msi/tests/opt/scr_test.ps1:8-10,18`
- **현재 동작**: 게이트마다 `Remove-Item -Recurse -Force $d` 후 tgz를 다시 풀어 `__pycache__`가 사라진다. 그래서 src 전체와 테스트 모듈 약 50개 (test_stt.py는 2500행 이상)를 매번 컴파일하고 pytest의 assertion rewrite도 매번 다시 한다. 출력은 `Select-Object -Last 30`만 남아 테스트별 시간을 볼 수 없고, 135 s가 어디에 쓰이는지 기록이 없다.
- **제안**: `$env:PYTHONPYCACHEPREFIX = 'D:\aa-opt\pycache'`를 설정한다 (scratch 경로가 항상 같고 tar가 mtime을 복원하므로 바뀌지 않은 파일의 pyc가 유효하다; pytest의 rewrite pyc도 이 prefix를 따른다). pytest에 `--durations=40 --durations-min=0.5`를 추가하고 전체 출력을 `$d\..\scr_test_last.log`에 Tee한 뒤 화면에는 지금처럼 마지막 30줄만 보인다.
- **기대 효과**: 측정 필요. 정적 추정으로 컴파일 + rewrite 약 2-5 s가 게이트마다 줄어든다. durations 기록은 DEV-01, 02, 06, 07의 측정 기반이 된다. (근거 유형: 정적 추정)
- **무손실 근거**: pyc는 소스의 mtime과 크기로 검증되는 같은 바이트코드이고 테스트와 단언은 그대로이다.
- **잃을 수 있는 것**: mtime과 크기가 같은데 내용이 다른 파일이 오면 낡은 pyc가 쓰인다 (편집은 mtime을 바꾸므로 실질적으로 없으나, 완전히 닫으려면 `--invalidation-mode checked-hash`로 미리 컴파일한다). 캐시 폴더 디스크 수십 MB.
- **검증 방법**: 같은 tgz로 게이트를 두 번 돌려 두 번째의 wall 감소와 통과 수 동일을 확인하고, 파일 하나를 고친 tgz에서 그 변경이 반영되는지 (실패하는 단언 삽입) 확인한다.
- **선행 기록**: R150 (scr_test.ps1 수정 이력); 이 점은 없다

#### DEV-10 · score_meeting.score가 같은 R 대 H 정렬을 두 번 계산한다
- **등급**: 영향 B · 정확성 E0 · 공수 XS · 우선순위 P1 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `bench/score_meeting.py:90,105; src/audioanalizer/evaluation/metrics.py:90-98`
- **현재 동작**: 90행 `wer = word_errors([t[2] for t in R], [t[2] for t in H])`가 내부에서 `align`을 실행하고, 105행 `ops = align([t[2] for t in R], [t[2] for t in H])`가 같은 입력으로 O(W_r·W_h) DP와 역추적을 다시 실행한다. ab_compare는 arm마다 `score`를 부르므로 회의당 중복 DP가 2회이다.
- **제안**: metrics.py에 `errors_from_ops(n_ref, ops) -> Errors`를 두어 `word_errors`가 이를 쓰게 하고 (빈 쪽의 조기 반환은 유지), `score`는 두 쪽이 모두 비어 있지 않으면 `ops = align(Rt, Ht)`를 한 번 계산해 `wer = errors_from_ops(len(Rt), ops)`로 얻는다. `Rt`, `Ht` 리스트도 한 번만 만든다.
- **기대 효과**: `score`의 DP 3회분 중 1회 (약 1/3)를 없앤다. W 약 1만인 회의에서 약 1 s, full suite 비교 (회의 6개 x 2 arm)에서 수 초이다. quick 회의에서는 수십 ms이다. 측정 필요. (근거 유형: 정적 추정)
- **무손실 근거**: `align`은 결정적이며 같은 입력의 같은 결과를 재사용하고, 세는 루프도 `word_errors`와 같은 코드이다.
- **잃을 수 있는 것**: 없음: 순수 함수의 결과 재사용이며 빈 입력 경로는 기존 `word_errors`를 그대로 탄다.
- **검증 방법**: tests/test_score_meeting_window.py의 합성 회의와 실제 회의 JSON 하나에서 `score` 결과 dict가 전후 동일한지 비교한다.
- **선행 기록**: 없음

#### DEV-11 · 회의 채점의 단어별 정규화기 호출을 memo하고 두 arm이 참조 토큰을 공유한다
- **등급**: 영향 B · 정확성 E1 · 공수 XS · 우선순위 P1 · 분류 caching · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `bench/score_meeting.py:77-82,86-89,145; ops/msi/tests/opt/ab_compare.py:102,146-147`
- **현재 동작**: `tokens`는 항목마다 `norm(text).split()`을 호출한다. 참조는 단어 하나가 한 항목이므로 Whisper `EnglishTextNormalizer` (정규식 치환 수십 개 + 숫자 / 철자 처리)가 W_r + W_h회 호출된다. ab_compare는 `score(...) for d in (a.base, a.new)`로 같은 회의의 참조 XML 파싱과 참조 정규화를 arm마다 반복한다.
- **제안**: ab_compare.py와 score_meeting.main에서 정규화기를 한 번 `functools.lru_cache(maxsize=None)`로 감싸 `score`에 넘긴다 (키는 텍스트 문자열). 두 번째 arm의 참조 토큰과 반복되는 단어 (회의 어휘는 토큰 수의 일부)는 dict 조회가 된다. `reference(ann, meeting)`도 ab_compare 루프에서 회의당 한 번만 읽도록 `score`에 선택 인자 `ref=(words, segs)`를 둔다.
- **기대 효과**: 측정 필요 (단어 1개 호출 비용 미측정; 정적으로 수십 µs). W 약 1만 회의에서 호출 약 4만 회 (2 arm)가 고유 텍스트 수로 줄어든다. 회의당 약 1-2 s를 기대한다. (근거 유형: 측정 필요)
- **무손실 근거**: 정규화기가 호출 간 상태를 갖지 않는 순수 함수라면 memo는 같은 문자열을 돌려준다. 이 가정은 transformers 코드를 이 세션에서 읽지 않았으므로 테스트로 증명한다.
- **잃을 수 있는 것**: 정규화기에 숨은 상태가 있으면 결과가 달라진다 (테스트로 배제). 캐시 메모리는 고유 텍스트 수에 비례한다 (수 MB 이하).
- **검증 방법**: 실제 회의 JSON에서 memo 유무의 `tokens(R)`, `tokens(H)` 리스트와 `score` dict가 동일한지 검사한다. ab_compare의 회의 구간 timer를 비교한다.
- **선행 기록**: 없음

#### DEV-12 · run_asr의 STT 단계에 runner의 gc freeze를 적용한다 (open lead 19)
- **등급**: 영향 B · 정확성 E0 · 공수 XS · 우선순위 P1 · 분류 architecture · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `bench/run_asr.py:280,294-301; src/audioanalizer/pipeline/runner.py:75-85,314-315`
- **현재 동작**: run_asr는 세션마다 `for st in stages: st(ctx)`로 Vad, LanguageId, Stt를 직접 호출한다. runner의 `_freeze_gc()` (STT 앞에서 `gc.collect()` 후 `gc.freeze()`, 끝에서 `gc.unfreeze()`)가 적용되지 않는다 [prior_art 69행, lead 19]. quick suite 6개 항목 중 4개와 full suite의 23개, 모든 fine-tune 벤치가 이 경로를 쓴다.
- **제안**: stage 루프에서 `st.name == runner._FREEZE_BEFORE` 직전에 `froze = runner._freeze_gc()`를 부르고 (환경 변수 `AUDIOANALIZER_GC_FREEZE=0`을 같이 존중), 세션 처리 뒤 `finally`에서 `if froze: gc.unfreeze()`를 부른다 (runner.py:314-315와 같은 짝). 세션마다 unfreeze하므로 다중 세션 프로세스에서 얼린 뒤 죽은 객체가 다음 세션 전에 수거된다.
- **기대 효과**: 측정 필요. 회의에서 freeze 뒤 STT 구간 GC가 0.29 s이다 [TIME BUDGET]. run_asr 세션의 freeze 전 GC 시간은 재지 않았다 (`gc_meas.ps1`로 측정). 세션당 0.x s 수준을 기대한다. (근거 유형: 측정 필요)
- **무손실 근거**: 수집 시점만 바뀌고 계산은 그대로이다. runner에서 같은 조작의 출력 동일성이 tests/test_gc_freeze.py:105-110으로 검증되어 있다.
- **잃을 수 있는 것**: 벤치 경로만 빨라지므로 이전 arm의 run_asr wall과는 같은 코드로 다시 재야 비교가 된다. freeze 중 순환 쓰레기가 세션 끝까지 남아 RAM이 조금 늘 수 있다 (runner와 같은 성질; peak RAM 규칙으로 확인).
- **검증 방법**: fleurs_en_us, fleurs_ko_kr를 freeze on / off로 교대 3회 실행해 jsonl 동일, peak RAM +10 % 이내, `gc.callbacks` 시간 차를 확인한다.
- **선행 기록**: R42 (lead 18, 19: 이름만 있고 실행되지 않았다)

#### FTS-04 · LoRALinear.forward의 fp32 올림 cast는 autocast 안에서 곧바로 bf16으로 되돌려지는 죽은 일이다
- **등급**: 영향 B · 정확성 E1 · 공수 XS · 우선순위 P1 · 분류 gpu-inference · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `scripts/finetune/lora.py:42-45; scripts/finetune/whisper_lora.py:388-389; scripts/finetune/whisper_lora.py:361-362`
- **현재 동작**: `z = self.drop(x).to(self.lora_a.dtype) @ self.lora_a.t() @ self.lora_b.t()`에서 bf16 activation을 fp32로 복사한다. 그런데 학습과 dev 평가의 forward는 항상 `torch.autocast('cuda', dtype=bf16)` 안이고 matmul은 autocast 대상이라 두 피연산자가 다시 bf16으로 cast된다. 384개 모듈 × (forward + checkpoint 재계산 + backward)마다 큰 텐서(encoder 층당 sample당 약 1730만 원소)가 bf16 -> fp32 -> bf16으로 왕복한다.
- **제안**: `xd = self.drop(x)`로 받은 뒤 `torch.is_autocast_enabled()`가 False일 때만 `xd = xd.to(self.lora_a.dtype)`를 한다. autocast 안에서는 matmul이 받는 값이 지금과 같다(bf16 -> fp32 -> bf16 왕복은 값을 보존한다). 별개의 E3 선택지: LoRA 경로를 주석의 의도대로 fp32로 계산하려면 그 부분을 `autocast(enabled=False)`로 감싸야 하는데, 이는 궤적을 바꾸므로 프로젝트의 A/B 규칙으로만 채택할 수 있다.
- **기대 효과**: 측정 필요. 정적 추정: encoder만 sample당 forward 한 번에 약 3.3 GB의 메모리 쓰기 + 모듈당 kernel 2개가 줄고, 재계산과 backward까지 약 3배이다. step의 2-5 % 수준으로 본다. fc2 입력의 fp32 임시 텐서(sample당 30.7 MB)도 없어진다. (근거 유형: 측정 필요)
- **무손실 근거**: bf16 -> fp32 -> bf16은 무손실이고 dropout과 matmul은 같은 순서와 같은 dtype으로 실행된다. 따라서 forward 값과 gradient가 비트 단위로 같아야 한다. 테스트로 증명한다.
- **잃을 수 있는 것**: CUDA autocast에서 `@`(matmul)가 fp32 입력을 bf16으로 내린다는 전제가 틀리면 E3가 된다. 먼저 `z.dtype`으로 확인한다. autocast 밖 호출은 조건문으로 현행을 유지한다.
- **검증 방법**: MSI에서 autocast(bf16) 안의 `z.dtype == torch.bfloat16`을 확인한다. 같은 seed로 변경 전후의 한 step 출력과 `lora_a.grad`, `lora_b.grad`를 `torch.equal`로 비교한다. 10 step의 평균 시간을 잰다.
- **선행 기록**: 없음

#### FTS-11 · cv_prepare.round_robin이 깊이마다 모든 화자를 훑는다: O(Sp × Dmax)
- **등급**: 영향 B · 정확성 E0 · 공수 XS · 우선순위 P1 · 분류 algorithmic-complexity · 분석가 신뢰도 high · **검증 미완**
- **위치**: `scripts/finetune/cv_prepare.py:102-119; scripts/finetune/cv_prepare.py:167-174; scripts/finetune/cv_accent_subset.py:163`
- **현재 동작**: `layer = [by_spk[s][depth] for s in spks if depth < len(by_spk[s])]`를 depth가 가장 많은 화자의 clip 수에 이를 때까지 반복한다. cv_prepare는 cap 적용 전의 pool 전체에 이를 돌린 뒤 167행 루프에서 cap에 닿으면 버린다. 화자가 수만 명이고 한 화자가 수만 clip을 가진 언어(English)에서는 반복이 10^9 단위가 된다.
- **제안**: generator로 바꾼다: `active = spks`로 시작해서 depth마다 `active = [s for s in active if depth < len(by_spk[s])]`로 줄이고 `yield by_spk[s][depth]`를 한다. 총 O(K + Sp)이다. cv_prepare의 167행 루프는 cap에서 break하므로 필요한 깊이까지만 돈다. cv_accent_subset 163행은 `list(...)`로 받는다.
- **기대 효과**: Sp × Dmax 항이 없어진다. 예: 8만 화자 × 3만 깊이 = 2.4 × 10^9 반복 × 약 50 ns = 약 2분. 작은 언어에서는 0에 가깝다. 측정 필요. (근거 유형: 정적 추정)
- **무손실 근거**: 화자 순서(shuffle 결과)와 화자 안의 clip 순서가 같고 depth별 방출 순서도 같다. rng 소비는 shuffle뿐이라 변하지 않는다.
- **잃을 수 있는 것**: 없음. generator를 두 번 순회하는 호출부가 없음을 확인했다(두 호출부 모두 한 번만 순회한다).
- **검증 방법**: 무작위 pool에서 옛 구현의 list와 새 generator의 list가 같은지 테스트한다(여러 seed, 치우친 화자 분포).
- **선행 기록**: 없음

#### FTS-12 · stream 모드의 tarfile이 지나간 모든 member의 TarInfo를 쌓는다(Python 3.12): 큰 archive에서 RAM이 GB 단위로 는다
- **등급**: 영향 B · 정확성 E0 · 공수 XS · 우선순위 P1 · 분류 memory-ram · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `scripts/finetune/cv_prepare.py:85-88; scripts/finetune/cv_prepare.py:188-199; scripts/finetune/cv_accent_subset.py:176-186`
- **현재 동작**: `with tarfile.open(archive, 'r|gz') as tar: for m in tar:`로 archive 전체를 훑는다. Python 3.12의 `TarFile.next()`는 stream 모드에서도 읽은 TarInfo를 `tar.members`에 계속 append한다. clip이 100만 개를 넘는 archive에서는 TarInfo(이름 문자열과 pax header dict 포함)가 pass 내내 남는다.
- **제안**: 세 루프 안에서 일정 간격(예: member 10,000개)마다 `tar.members.clear()`를 부른다. 이 루프들은 `tar.extractfile(m)`에 방금 받은 TarInfo를 직접 넘기므로 `members` 조회에 의존하지 않는다.
- **기대 효과**: 측정 필요. 정적 추정: M × 약 0.5-1 kB이므로 M = 150-240만(English)에서 약 1-2 GB이다. 작은 언어에서는 수십 MB이다. (근거 유형: 정적 추정)
- **무손실 근거**: 읽는 바이트와 추출되는 파일은 같고 tarfile의 내부 cache만 비운다.
- **잃을 수 있는 것**: 3.12의 `next()`가 members에 쌓는다는 것은 표준 라이브러리 지식에 근거한 것이므로 MSI의 tarfile.py에서 확인해야 한다. 이미 쌓지 않는 버전이면 효과만 없고 해는 없다.
- **검증 방법**: 잘린 English archive의 present scan에서 `len(tar.members)`와 프로세스 RSS를 변경 전후로 기록한다. 추출 결과의 파일 목록과 크기가 같은지 본다.
- **선행 기록**: 없음

#### FTS-14 · ecapa_finetune이 test 파형 전체를 학습 전에 decode해서 학습 내내 RAM에 둔다
- **등급**: 영향 B · 정확성 E0 · 공수 XS · 우선순위 P1 · 분류 memory-ram · 분석가 신뢰도 high · **검증 미완**
- **위치**: `scripts/finetune/ecapa_finetune.py:255-257; scripts/finetune/ecapa_finetune.py:388; scripts/finetune/ecapa_finetune.py:426; scripts/finetune/ecapa_finetune.py:463`
- **현재 동작**: `te_wav = load_full(...)`가 255-256행에서 dev와 함께 만들어지지만 처음 쓰이는 곳은 학습이 끝난 뒤의 388행이다. cv_accent_subset 기본값(label당 test 600 clip)에서 label이 16개이면 최대 9,600 clip의 float32 파형이 수 시간 동안 남는다.
- **제안**: `te_wav`의 decode를 `hist.close()` 뒤, 388행 직전으로 옮긴다. `load_full`은 clip index로 seed를 주므로 결과는 같다. 늦게 발견되는 오류를 막기 위해 학습 전에 test 파일의 존재만 확인한다.
- **기대 효과**: 측정 필요. 정적 추정: 9,600 clip × 평균 5 s × 64 kB/s = 약 3 GB의 학습 중 RAM이다(실제 clip 수는 data 폴더의 stats.json에 있다). 첫 step까지의 시간도 그 decode만큼 줄지만 총 시간은 같다. (근거 유형: 정적 추정)
- **무손실 근거**: 같은 함수, 같은 인자, 같은 seed로 같은 배열을 만든다. 시점만 달라진다.
- **잃을 수 있는 것**: test clip의 decode 오류가 학습 뒤에야 드러난다. 존재 확인으로 대부분 막지만 손상된 mp3는 남는다. 그 경우에도 model.pt와 train.jsonl은 이미 저장되어 있다.
- **검증 방법**: --max-train과 --max-eval을 작게 둔 smoke run에서 변경 전후의 report.json을 비교한다(settings와 시간 필드 제외).
- **선행 기록**: 없음

#### FTS-15 · accent_norms: 화자마다 Vad()를 새로 만들어 Silero를 다시 load하고, worker마다 Prosody thread 4개가 겹친다
- **등급**: 영향 B · 정확성 E1 · 공수 XS · 우선순위 P1 · 분류 model-lifecycle · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `scripts/accent_norms.py:121-156; scripts/accent_norms.py:289-292; scripts/accent_norms.py:321-322; src/audioanalizer/pipeline/stages/vad.py:67; src/audioanalizer/pipeline/stages/vad.py:95-101; src/audioanalizer/dsp.py:69-76; src/audioanalizer/pipeline/stages/prosody.py:158`
- **현재 동작**: `speaker_features`는 job마다 `Vad()(ctx)`를 부른다. Silero 모델은 instance 속성 `_silero_model`에만 cache되므로 화자마다 `load_silero_vad()`가 다시 돈다(화자 수는 최대 label 수 × max_speakers). Prosody는 `ThreadPoolExecutor(dsp.cpu_threads())`(MSI에서 4)를 쓰는데 스크립트는 OMP와 MKL만 1로 묶는다. docstring 예시의 worker 6개이면 12 논리 CPU에 Prosody thread가 24개이다.
- **제안**: worker 프로세스마다 `Vad` instance 하나를 모듈 전역에 두고 재사용한다. `__main__` 블록의 env 기본값에 `AUDIOANALIZER_CPU_THREADS=1`(dsp.cpu_threads가 읽는 변수)을 workers > 1일 때 추가한다.
- **기대 효과**: 측정 필요. (화자 수 - worker 수) × `load_silero_vad()` 시간에 과다 thread 해소분이 더해진다. 화자 1,900명에서 load가 0.1-0.3 s이면 CPU 3-10분이다. (근거 유형: 측정 필요)
- **무손실 근거**: Vad는 주석대로 호출 사이에 모델만 cache하므로 같은 값이 기대되지만, 녹음 사이의 모델 상태 초기화는 테스트로 확인해야 한다. `run_blocks`는 미리 잡은 배열의 서로 겹치지 않는 구간에 쓰므로 thread 수는 값에 영향이 없다.
- **잃을 수 있는 것**: Silero의 내부 상태가 화자 사이에 남으면 speech region이 달라진다(aspect 1). 테스트에서 다르면 Vad 재사용은 버리고 thread 설정만 넣는다.
- **검증 방법**: 화자 20명을 새 instance 방식과 재사용 방식으로 돌려 speakers.jsonl의 행이 같은지 본다. 화자당 평균 시간을 잰다.
- **선행 기록**: R54 (Silero의 process 전역 thread 설정과 유휴 worker thread), R136 (CPU thread 4개 초과는 이득이 작다)

#### FTS-16 · tarfile stream의 읽기 block이 10 kB 기본값이다: 수십 GB pass에서 Python 루프와 os.read가 수백만 번 돈다
- **등급**: 영향 B · 정확성 E0 · 공수 XS · 우선순위 P1 · 분류 io · 분석가 신뢰도 low · **검증 미완**
- **위치**: `scripts/finetune/cv_prepare.py:60; scripts/finetune/cv_prepare.py:85; scripts/finetune/cv_prepare.py:188; scripts/finetune/cv_accent_subset.py:176`
- **현재 동작**: `tarfile.open(archive, 'r|gz')`는 `bufsize` 기본값 20 × 512 = 10,240 B로 압축 파일을 읽고, block마다 Python 수준에서 `decompress`를 한 번 부른다. 95 GB archive이면 block이 약 930만 개이다. mp3는 거의 압축되지 않으므로 inflate 자체가 빠르고, 그만큼 block당 Python 비용의 비중이 크다.
- **제안**: 네 곳의 `tarfile.open(..., bufsize=N)`에 더 큰 N을 준다. 단 `_Stream._read`가 호출마다 남은 buffer를 slice로 복사하므로 너무 큰 N은 오히려 느리다. 2 GB prefix에서 10 kB / 64 kB / 256 kB를 재서 가장 빠른 값을 고른다.
- **기대 효과**: 측정 필요. 정적 추정으로 pass 시간의 10-25 %이다(block 수가 1/6-1/25로 줄고, member당 복사가 조금 는다). (근거 유형: 측정 필요)
- **무손실 근거**: 같은 gzip stream을 같은 순서로 푼다. 읽기 단위만 다르다.
- **잃을 수 있는 것**: 잘린 archive에서 예외가 나는 지점이 block 경계에 따라 달라져 마지막 몇 clip의 판정이 바뀔 수 있다. present_clips.txt cache와 맞추려면 scan pass와 추출 pass가 같은 bufsize를 써야 하고, 값을 바꾼 뒤에는 present 목록을 옛 것과 비교해야 한다.
- **검증 방법**: 온전한 작은 archive에서 추출 파일의 hash를 비교한다. 잘린 archive에서 `present_clips.txt`를 옛 것과 diff한다. pass의 wall을 잰다.
- **선행 기록**: 없음

#### DEV-06 · model-free 파이프라인 전체 실행 약 37회 중 같은 입력/같은 구성의 실행을 재사용한다
- **등급**: 영향 B · 정확성 E1 · 공수 S · 우선순위 P1 · 분류 redundant-work · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `tests/test_e2e_model_free.py:44-49,117-136,238-248; tests/test_child_stage.py:28-36,62-99,201-206; tests/test_gc_freeze.py:58-68,105-110`
- **현재 동작**: 30초 합성 대화로 `run(...)` 전체를 e2e 24회 (fixture 1, offline 1, 실패 단계 parametrize 13, prefetch 1, `_run_with` 3, beside 2, `_beside_run` 3), gc_freeze 5회, child_stage 6회, cli 2회 실행한다. `_before_prosody()`는 5회 호출되며 매번 ingest부터 align까지 다시 돈다. `test_prosody_beside_the_tail...`의 `beside` 실행은 module fixture `result`와 stages, config, 입력이 같다.
- **제안**: (1) `_before_prosody()`를 한 번 계산해 두고 호출마다 `copy.deepcopy`를 돌려준다 (5회 -> 1회 + 복사 4회). (2) `test_prosody_beside_the_tail...`의 `beside`를 fixture `result`로 대체한다 (전제: `_runs_beside` 단언 유지). (3) 실패 단계 parametrize 13회는 단언이 STAGE_FAILED 목록과 schema 검증뿐이므로 입력을 대화의 앞 9초로 줄이는 방안이 있으나, 검증 재료가 줄어드는 변경이므로 소유자 판단으로 둔다.
- **기대 효과**: 측정 필요. laptop profile (2분에 약 2 s)로 30초 실행 1회 약 0.4-0.5 s라면 (1)+(2)로 약 1.5-2.5 s, (3)까지 하면 약 4 s를 더 줄인다. (근거 유형: 정적 추정)
- **무손실 근거**: (1)은 결정적 계산의 deepcopy이고 (2)는 같은 입력의 같은 실행 결과이다. deepcopy가 Context의 모든 필드를 보존하는지는 테스트로 증명한다 (`_canon` 비교). (3)은 테스트 입력이 바뀌므로 E0가 아니다.
- **잃을 수 있는 것**: (2)에서 fixture 실행과 테스트 사이에 다른 테스트가 모듈 상태 (`R._BESIDE`)를 monkeypatch한 채 끝나면 비교 대상이 달라진다 (monkeypatch는 테스트 끝에 복원되므로 정상 흐름에서는 없다). (3)은 '나머지로 JSON이 만들어진다'는 검증의 재료를 줄인다.
- **검증 방법**: `_canon(_before_prosody())`와 deepcopy 경로의 동일성 테스트. 전후 `pytest --durations=40 tests/test_e2e_model_free.py tests/test_child_stage.py`.
- **선행 기록**: 없음

#### DEV-09 · align의 행 kernel을 int32 + uint8 코드 + out= 버퍼로 바꾼다 (같은 정수 연산)
- **등급**: 영향 B · 정확성 E1 · 공수 S · 우선순위 P1 · 분류 numerics · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/evaluation/metrics.py:57-72`
- **현재 동작**: 행마다 int64 임시 배열을 약 10개 새로 만든다 (`diag`, `up`, `cand`, `cand - idx`, accumulate, `+ idx`, 비교 2개, `np.where` 2개). `np.where(cur[1:] == diag, _DIAG, np.where(cur[1:] == up, _UP, _LEFT))`는 int64 배열 두 개를 만든 뒤 uint8 행에 대입한다. 행당 메모리 이동이 약 13 x 8·W_h 바이트이고 전체는 O(W_r·W_h)이다. 회의 하나의 비교 (ab_compare)에서 DP 7회분이 돈다.
- **제안**: `a`, `b`, `idx`, `prev`, `cur`, `diag`, `up`, `cand`를 int32로 하고 (`n + m + 1 < 2**31`일 때만; 아니면 지금 경로) 행 밖에서 한 번 할당해 `np.not_equal(b, a[i-1], out=neq)`, `np.add(prev[:-1], neq, out=diag)`, `np.add(prev[1:], 1, out=up)`, `np.minimum(diag, up, out=cand[1:])`, `np.subtract(cand, idx, out=cand)`, `np.minimum.accumulate(cand, out=cur)`, `np.add(cur, idx, out=cur)`로 계산하고 `prev`, `cur` 버퍼를 맞바꾼다. 코드 행은 uint8 스칼라로 `np.where(eq_d, U8(0), np.where(eq_u, U8(1), U8(2)))`를 만든다 (DIAG 우선, 다음 UP, 나머지 LEFT: 지금과 같은 우선순위).
- **기대 효과**: 측정 필요. 메모리 이동이 절반 이하로 줄어 큰 스트림 (W 약 1만)에서 약 1.5-2.5배를 기대한다. full suite 비교 (회의 6개 x DP 7회분)에서 수 초에서 십수 초이다. quick 회의 (W 약 900)에서는 수십 ms이다. (근거 유형: 정적 추정)
- **무손실 근거**: 모든 값이 n+m 이하의 정수이므로 int32에서 같은 값이 나오고 backpointer 코드와 역추적이 동일하다. 옛 구현과의 ops 리스트 동일성을 테스트로 증명한다.
- **잃을 수 있는 것**: overflow guard를 빠뜨리면 2^31 이상에서 틀린다 (그 크기는 backpointer 메모리 때문에 어차피 실행 불가이지만 guard를 둔다). NumPy 1.26과 2.x의 스칼라 승격 차이 (uint8 스칼라의 `np.where`)를 두 버전에서 확인한다.
- **검증 방법**: tests/test_speed_equivalence.py에 옛 `align`을 두고 무작위 스트림 (어휘 2-8개로 동점 다수, 빈 쪽, 길이 0-25와 1500)에서 `ops`가 완전히 같은지 검사한다. 1만 x 1만 timer를 전후 비교한다.
- **선행 기록**: 없음

#### DEV-13 · ab_suite에 두 arm을 항목별로 교대 실행하는 모드를 넣는다 (6개 항목 전체)
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 dev-loop · 분석가 신뢰도 low · **검증 미완**
- **위치**: `ops/msi/tests/opt/ab_suite.ps1:17-23,80-115; ops/msi/tests/opt/cli_wall.ps1:17,98-121`
- **현재 동작**: ab_suite는 arm 하나의 항목을 모두 돌리고, 다른 arm은 별도 job으로 (수 시간 뒤일 수 있다) 돈다. 기록된 drift는 round 사이 약 9 % (카드 clock), 기계 상태로 약 10 %, 같은 코드의 quick suite 902 s 대 880 s이다 [§1.3]. 교대 실행 도구인 cli_wall.ps1은 meet와 mixde 2개 항목만 다루므로 run_asr 4개 항목 (Granite, Qwen3-ASR, Whisper 경로)은 교대로 확인할 수단이 없다.
- **제안**: `ab_suite.ps1 -Arms A,B -Rounds r`: 항목마다 round가 홀수면 A, B 순서, 짝수면 B, A 순서로 연달아 실행하고 출력은 `runs\<arm>-<suite>-r<k>\`에 둔다 (기존 재개 규칙 유지). ab_compare에 round별 항목 차이 (new - base)의 평균과 최소 / 최대를 Cost 표에 더하는 선택 인자를 둔다. 정확도와 출력 동일성 검사는 지금과 같이 round마다 그대로 실행한다.
- **기대 효과**: 초 단위 이득이 아니다. 같은 검사를 유지하면서 drift (9-10 %)가 항목 차이에서 상쇄되어 1-2 % 변경의 판정에 필요한 반복이 줄어든다. 대신 판정마다 base를 다시 돌린다 (round당 +약 307 s). 실효는 측정 필요. (근거 유형: 측정 필요)
- **무손실 근거**: 실행 순서와 출력 폴더만 바뀐다. 각 실행은 지금과 같은 ab_run 프로세스이다.
- **잃을 수 있는 것**: 연달아 도는 두 번째 실행이 첫 번째가 데운 파일 캐시와 GPU 온도를 물려받으므로 round 순서를 뒤집어 상쇄해야 한다 (r >= 2). base를 매번 다시 돌리는 시간이 든다.
- **검증 방법**: 같은 arm을 A, B 양쪽에 넣어 (A/A) round 2회의 항목별 차이 분포가 지금의 base 대 base-r2 차이 (2.4 %)보다 좁은지 확인한다.
- **선행 기록**: R148, cli_wall.ps1 (2개 항목 교대, 채택); 새 점은 run_asr 항목을 포함한 6개 전체의 교대이다

#### FTS-02 · whisper_eval은 결과를 끝에서만 쓰므로 중단되면 그때까지의 decode를 전부 잃는다: 행 단위 append와 resume
- **등급**: 영향 B · 정확성 E1 · 공수 S · 우선순위 P1 · 분류 dev-loop · 분석가 신뢰도 high · **검증 미완**
- **위치**: `scripts/finetune/whisper_eval.py:148-166`
- **현재 동작**: `rows`와 `errs`를 메모리에만 모으고 루프가 끝난 뒤 `write_utts(args.out / 'utts.tsv', rows)`를 한 번 부른다. registry R151은 bench를 세션 경계에서 멈춘다고 하고 `run_asr.py`는 출력을 이어 쓴다고 적지만, 이 스크립트에는 그 기능이 없다. 1000 clip 평가가 중간에 멈추면 0에서 다시 시작한다.
- **제안**: clip마다 한 행(path, ref, hyp, units, sub, del, ins, 오디오 초)을 `utts.part.tsv`에 append하고 flush한다. 시작할 때 part 파일의 header(base, adapter 경로와 stat, beam, data, split)가 현재 인자와 같으면 이미 있는 path를 건너뛰고 그 행을 `rows`/`errs`에 복원한다. 끝에서 지금과 같은 `utts.tsv`와 `summary.json`을 쓰고 part 파일을 지운다. decode 시간은 part의 sidecar에 누적해서 `decode_x_realtime`을 유지한다.
- **기대 효과**: 중단 한 번당 이미 끝낸 clip 수 × clip당 decode 시간(encoder 약 0.25 s + beam step 17 ms × token 수)을 다시 쓰지 않는다. 중단이 없으면 0이다. 중단 빈도는 MSI 작업 로그로 확인해야 한다. (근거 유형: 측정 필요)
- **무손실 근거**: clip별 decode는 서로 독립이다(sampling fallback은 decode마다 고정 seed를 쓴다: stt_models.py:1122 주석). 따라서 이어 푼 결과는 한 번에 푼 결과와 같아야 한다. 테스트로 증명한다.
- **잃을 수 있는 것**: adapter 파일이나 코드가 바뀐 뒤 옛 part를 이어 쓰면 섞인 결과가 나온다. header에 adapter의 size + mtime과 base, beam을 넣어 막는다.
- **검증 방법**: --limit 40을 한 번에 푼 utts.tsv와 20에서 죽인 뒤 이어 푼 utts.tsv의 바이트를 비교한다.
- **선행 기록**: R151 (run_asr.py는 resume하고 whisper_eval은 하지 않는다)

#### FTS-06 · whisper_lora.evaluate가 호출마다 worker를 spawn하고 고정 dev window 120개를 다시 decode한다. 마지막 평가는 같은 가중치로 두 번 돌 수 있다
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 caching · 분석가 신뢰도 high · **검증 미완**
- **위치**: `scripts/finetune/whisper_lora.py:351-369; scripts/finetune/whisper_lora.py:371-374; scripts/finetune/whisper_lora.py:415-418; scripts/finetune/whisper_lora.py:433-437`
- **현재 동작**: `dev_set`은 seed 12345로 고정된 window라서 batch 내용이 매번 같다. 그런데 `evaluate()`는 호출마다 `DataLoader(num_workers=min(2, workers))`를 새로 만든다. Windows에서는 worker마다 torch를 import하고 dataset(feature extractor 포함)을 unpickle한 뒤 mp3 decode와 log-mel을 다시 한다. 그동안 GPU는 논다. 또 `total_steps % eval_every == 0`이면 415-418행의 평가 직후에 435행에서 같은 가중치로 다시 평가한다.
- **제안**: 첫 `evaluate()`에서 collate된 batch(feats float16, dec, lab)를 list로 보관하고(large-v3에서 120 × 128 × 3000 × 2 B = 약 92 MB) 이후 호출은 그 list를 같은 순서로 돈다. 마지막 주기 평가의 step을 기억해서 `step`이 같으면 435행은 그 값을 재사용한다.
- **기대 효과**: 평가 한 번당 worker 시작(torch import 약 2.1 s + transformers import 약 3 s, registry의 import 수치) + 첫 batch 대기 = 약 5-10 s의 GPU 유휴가 없어진다. 횟수는 P/eval_every + 2이다. 중복된 마지막 평가는 window 120개의 forward 전체가 없어진다. 측정 필요. (근거 유형: 정적 추정)
- **무손실 근거**: 같은 batch 텐서를 같은 순서로 같은 kernel에 넣는다. 재사용하는 마지막 값은 같은 가중치의 같은 계산 결과이다. 학습 가중치에는 영향이 없다.
- **잃을 수 있는 것**: RAM이 약 92 MB 는다. dev clip 파일이 실행 중에 바뀌는 경우는 대상이 아니다.
- **검증 방법**: 같은 가중치에서 cache 전후의 dev loss가 `==`인지 확인한다. train.log에서 평가 구간의 시간을 변경 전후로 비교한다.
- **선행 기록**: 없음

#### FTS-07 · 중단 신호는 optimizer step 뒤, 평가 뒤에만 확인되고 Windows의 강제 종료는 잡지 못한다: 최대 ckpt_every step의 학습을 다시 해야 한다
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 dev-loop · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `scripts/finetune/whisper_lora.py:342-349; scripts/finetune/whisper_lora.py:399-400; scripts/finetune/whisper_lora.py:415-425`
- **현재 동작**: `on_signal`은 flag만 세우고 flag는 `if micro % args.accum: continue`를 지난 뒤, 그리고 `evaluate()`가 끝난 뒤에야 확인된다. Windows에서는 SIGTERM handler가 외부 종료(TerminateProcess)에 불리지 않고 SIGBREAK는 등록되어 있지 않다. 따라서 MSI의 작업 runner가 프로세스를 죽이면 마지막 주기 checkpoint(기본 200 step마다) 이후의 step이 모두 사라진다.
- **제안**: (1) `signal.SIGBREAK`가 있으면 같은 handler를 등록한다. (2) optimizer step마다 `run / 'STOP'` 파일이 있는지 확인하고 있으면 flag를 세운다. (3) flag 확인을 415행의 평가 앞으로 옮긴다. 중단으로 건너뛴 평가는 `--resume` 때 metrics.jsonl에 그 step의 eval 기록이 없으면 먼저 실행해서 기록 누락을 막는다.
- **기대 효과**: 강제 종료 한 번당 평균 ckpt_every/2 = 100 step의 재계산이 없어진다(MSI에서 step 하나는 window 16개의 forward/backward). Spot의 30 s 예고 안에 평가(window 120개)를 기다리지 않게 된다. MSI runner의 중단 방식을 확인해야 한다. (근거 유형: 측정 필요)
- **무손실 근거**: 중단이 없을 때는 계산 경로가 같다(step마다 stat 한 번만 추가). 중단 때는 같은 checkpoint 형식을 같은 시점 규칙(step 경계)으로 쓴다.
- **잃을 수 있는 것**: STOP 파일이 남아 있으면 다음 실행이 곧바로 멈춘다. 시작할 때 지우고 로그를 남긴다. 평가 순서 이동은 resume 때의 보충 평가와 함께 넣어야 dev_loss 기록이 빠지지 않는다.
- **검증 방법**: tiny 모델로 STOP 파일을 만든 뒤 `ckpt/step_N`이 생기고 `--resume`이 그 step에서 이어지는지, metrics.jsonl의 eval step 집합이 중단 없는 실행과 같은지 테스트한다.
- **선행 기록**: R151 (세션 경계에서 작업을 멈춘다는 운영 사실)

#### FTS-08 · checkpoint 뒤의 --sync-cmd가 학습 루프를 막는다(약 566 MB 업로드 동안 GPU 유휴)
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 concurrency · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `scripts/finetune/whisper_lora.py:323-340; scripts/finetune/whisper_lora.py:438-439`
- **현재 동작**: `save_ckpt`는 adapter(47.2 M 파라미터 fp32 = 약 189 MB)와 AdamW 상태(약 378 MB)를 쓴 뒤 `subprocess.run(cmd, shell=True, capture_output=True)`로 동기화가 끝나기를 기다린다. 주기 checkpoint마다(기본 200 step) 유료 GPU가 업로드 시간만큼 멈춘다.
- **제안**: reason이 periodic이면 `subprocess.Popen`으로 띄우고 핸들을 보관한다. 다음 sync를 시작하기 전과 종료 직전(final, 신호, max_hours)에는 이전 프로세스를 `wait()`하고 rc를 로그에 남긴다. final과 중단 checkpoint의 sync는 지금처럼 동기로 둔다.
- **기대 효과**: 주기 checkpoint 수 × sync 시간이다. sync 시간은 train.log의 `checkpoint ...` 줄과 `sync rc` 줄의 시각 차이로 바로 읽을 수 있다(MSI와 GCP 로그, 저장소에는 없음). 측정 필요. (근거 유형: 측정 필요)
- **무손실 근거**: 학습 계산과 저장되는 파일은 그대로이고 외부 명령의 실행 시점만 겹친다.
- **잃을 수 있는 것**: 백그라운드 sync 중에 `keep_ckpts` 정리가 옛 폴더를 지우면 rsync가 사라진 파일을 만날 수 있다. 정리를 이전 sync의 `wait()` 뒤로 옮긴다. 예고 없는 종료 때 마지막 주기 checkpoint의 업로드가 덜 끝났을 수 있으나 지금도 같은 창이 있다.
- **검증 방법**: sync-cmd를 sleep 5로 두고 학습 step이 그 사이에 진행되는지, 종료할 때 모든 sync의 rc가 로그에 있는지 확인한다.
- **선행 기록**: 없음

#### FTS-09 · 시작과 resume마다 모든 clip을 느린 WhisperTokenizer로 다시 token화한다(모델을 GPU에 올린 뒤)
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 caching · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `scripts/finetune/whisper_lora.py:78-97; scripts/finetune/whisper_lora.py:238; scripts/finetune/whisper_lora.py:245; scripts/finetune/whisper_lora.py:261-262`
- **현재 동작**: `Clips.__init__`은 manifest의 모든 행에 `tokenizer.encode(...)`를 한 번씩 부른다(Python 구현 `WhisperTokenizer`). 이 작업은 `model.cuda()` 뒤에 있어서 그동안 GPU는 점유된 채 논다. `--resume`(Spot 선점 뒤 포함) 때마다 같은 일을 반복한다.
- **제안**: 언어 폴더별로 token id를 한 번 계산해서 `<split>.tok.npz`(이어 붙인 int32 배열 + offset)로 저장한다. key는 manifest의 size + mtime, base 모델 이름, tokenizer 파일의 hash, NO_SPACE 규칙이다. key가 같으면 읽기만 한다. `max_tokens`, dur 필터와 number-words 필터는 읽은 뒤에 지금과 같은 순서로 적용한다.
- **기대 효과**: K × clip당 encode 시간이다. 300 h cap(약 20만 clip)에서 clip당 0.2-1 ms로 잡으면 시작마다 40-200 s이다. 측정 필요: `Clips` 생성 전후에 timer를 둔다. (근거 유형: 정적 추정)
- **무손실 근거**: 같은 tokenizer가 낸 id를 그대로 저장하고 읽는다. key가 다르면 다시 계산한다.
- **잃을 수 있는 것**: tokenizer나 transformers 버전이 바뀌었는데 key가 같으면 옛 id를 쓰게 된다. key에 tokenizer 파일 hash와 transformers 버전을 넣는다. 데이터 폴더에 쓸 수 없으면 run 폴더에 둔다.
- **검증 방법**: cache 유무에 따른 `Clips.items`(path, ids, dur, lang)의 완전 동일성을 테스트한다.
- **선행 기록**: 없음

#### FTS-10 · ecapa_embed: chunk의 mp3 decode와 GPU encode가 번갈아 돌아 서로를 기다린다
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 concurrency · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `scripts/finetune/ecapa_embed.py:174-204`
- **현재 동작**: chunk(기본 2000 clip)마다 `pool.map(decode, chunk)`가 끝나기를 기다린 뒤 GPU encode를 한다. decode 중에는 GPU가, encode 중에는 decode thread 6개가 논다. 스크립트가 `decode_s`와 `encode_s`를 따로 재서 info.json에 적는 것이 그 구조를 보여 준다.
- **제안**: 현재 chunk의 GPU 루프에 들어가기 전에 다음 chunk의 decode future를 pool에 제출한다(한 chunk 앞서 읽기). trim과 `cut`은 지금처럼 main thread에서 record 순서대로 해서 `rng`의 소비 순서를 유지한다. 길이별 batch는 chunk 안에서 지금과 같이 만든다.
- **기대 효과**: split마다 약 min(decode_s, encode_s)이다. 두 값은 MSI의 `<out>/<locale>/info.json`에 이미 있다(저장소에는 없음). 측정 필요. (근거 유형: 측정 필요)
- **무손실 근거**: decode 결과, crop의 난수 순서, chunk 경계, batch 구성이 모두 같다. 실행 시점만 겹친다.
- **잃을 수 있는 것**: decode된 chunk 하나가 추가로 RAM에 있다(2000 clip × 약 5 s × 64 kB/s = 약 0.6-0.7 GB). 필요하면 앞서 읽기를 반 chunk로 줄인다.
- **검증 방법**: 변경 전후의 `<split>.npz`(emb, out, crop, sec)와 jsonl의 바이트를 비교하고 전체 wall을 잰다.
- **선행 기록**: 없음

#### FTS-13 · cv_prepare가 TSV 원문과 validated 전체 행 dict를 추출 pass가 끝날 때까지 들고 있다
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 memory-ram · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `scripts/finetune/cv_prepare.py:56-71; scripts/finetune/cv_prepare.py:98-99; scripts/finetune/cv_prepare.py:147-164; scripts/finetune/cv_accent_subset.py:70-81`
- **현재 동작**: `read_tables`는 TSV 다섯 개를 str로 통째로 돌려주고(`train.tsv`는 두 스크립트 어디서도 쓰지 않는다) `tables`는 main이 끝날 때까지 살아 있다. `rows()`는 `list(csv.DictReader(...))`로 validated의 모든 행을 13열 dict로 만든다. cv_accent_subset 77행도 list를 만든 뒤 순회한다. 그 위에서 수십 GB짜리 추출 pass가 돈다.
- **제안**: `rows`를 지연 순회(generator)로 바꾸고 필터를 통과한 행만 남긴다. `len(validated)`는 counter로 센다. 각 표는 파싱 직후 `tables.pop(name)`으로 놓는다. 사용처에 필요한 열(client_id, path, sentence_id, sentence, FIELDS)만 담은 dict를 보관한다. `WANT`에서 train.tsv를 빼는 것은 archive에 없을 때의 오류 조건이 바뀌므로 따로 판단한다.
- **기대 효과**: 측정 필요. 확실한 몫은 TSV 원문이다(문자열 안에 Latin-1 밖 문자가 있으면 문자당 2-4 B: English validated.tsv는 수백 MB -> 0.5-2 GB). 여기에 걸러진 행의 dict와 안 쓰는 열의 문자열이 더해진다. (근거 유형: 정적 추정)
- **무손실 근거**: 같은 행을 같은 순서로 같은 조건으로 거른다. 보관 형태와 수명만 달라진다.
- **잃을 수 있는 것**: `record()`와 `round_robin`이 쓰는 열을 빠뜨리면 KeyError가 난다. 보관 열 목록을 한 곳에서 정의하고 테스트한다.
- **검증 방법**: 작은 합성 archive에서 변경 전후의 train/dev/test.jsonl과 stats.json(created 제외)을 바이트 비교한다. English에서 peak RSS를 잰다.
- **선행 기록**: 없음

### 6.13.4 채택 후보 (영향 C: 미세 최적화 · 코드 건강)

#### DEV-14 · run_asr가 단계별 (vad / language_id / stt) 시간을 남기지 않는다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 dev-loop · 분석가 신뢰도 high · **검증 미완**
- **위치**: `bench/run_asr.py:294-301,322-323; ops/msi/tests/opt/ab_compare.py:179-182`
- **내용**: 세션의 stage 루프 전체를 `sec = time.perf_counter() - t` 하나로 재고 그 값만 출력한다. analyze 항목은 `stage_times_sec`가 있어 ab_compare가 단계별 시간을 싣지만 (179-182행), run_asr 항목 4개는 wall 하나뿐이라 0.3-0.7 s 변경을 '구성요소의 timer'로 판정할 수 없고 별도 phases 스크립트를 돌려야 한다. → stage 루프에서 단계마다 `perf_counter` 차이를 `times[st.name]`에 모아 세션 출력 줄에 `vad 3.5 / language_id 1.2 / stt 31.0` 형태로 더하고, `--times PATH`가 주어지면 세션별 dict를 JSON lines로 쓴다 (jsonl 레코드는 건드리지 않는다). ab_suite는 `--times "$o\$name.times.jsonl"`을 넘기고 ab_compare가 이를 analyze와 같은 줄로 싣는다.
- **효과와 무손실 근거**: 실행 시간 이득은 없다. run_asr 경로 변경마다 따로 돌리던 phases job (항목당 41-59 s 이상)을 quick suite 결과로 대체할 수 있다. (정적 추정) / `perf_counter` 호출 6회와 별도 파일 쓰기만 추가되고 jsonl 레코드와 계산은 그대로이다.

#### DEV-15 · suite 시작 시 arm의 소스를 timer 밖에서 미리 컴파일한다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 dev-loop · 분석가 신뢰도 low · **검증 미완**
- **위치**: `ops/msi/tests/opt/ab_suite.ps1:56,80-99; ops/msi/tests/opt/ab_run.py:295,311`
- **내용**: arm 폴더는 tgz에서 새로 풀리므로 그 arm의 첫 항목 (quick에서는 항상 meet_EN2002b-5m)이 audioanalizer 하위 모듈 전체의 바이트코드 컴파일을 ab_run의 timer 안에서 치른다 (`import audioanalizer`만 t0 앞이고 stage 모듈은 `run()` 안에서 import된다). 같은 arm의 재실행 (예: base-r2)과 이후 cli_wall은 pyc가 있어 이 비용이 없다. 새 arm의 첫 회의 측정만 그만큼 불리하다. → ab_suite.ps1의 항목 루프 앞에서 `& $py -X utf8 -m compileall -q "$src\src"`를 한 번 실행한다 (timer 밖, 수 초). bench 스크립트는 `runpy.run_path`로 매번 컴파일되므로 대상이 아니다.
- **효과와 무손실 근거**: 측정 필요. 정적 추정으로 새 arm 첫 항목에서 약 0.5-1.5 s의 비제품 시간이 빠진다. 0.3-0.7 s 변경을 판정하는 회의 항목의 편향 하나가 없어진다. (정적 추정) / 첫 import 때 만들어질 것과 같은 pyc를 미리 만들 뿐이다.

#### DEV-16 · ab_compare의 전사 churn: 두 전사가 같으면 DP를 건너뛴다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `ops/msi/tests/opt/ab_compare.py:171-172`
- **내용**: 모든 analyze 출력에 대해 `ta, tb = english(...).split()` 후 `churn = word_errors(ta, tb).rate`로 base 전사 대 new 전사의 O(|ta|·|tb|) DP를 실행한다. 정확한 변경 (E0/E1) arm에서는 두 전사가 같은 것이 보통인데 ('0 output groups differ' [§1.3]) 그때도 전체 DP와 |ta|·|tb| 바이트 backpointer를 만든다. → `churn = 0.0 if (not ta or ta == tb) else word_errors(ta, tb).rate`로 바꾼다. 리스트 비교는 O(n)이고, 같은 열의 편집 거리는 0이므로 rate는 지금과 같은 0.0이다.
- **효과와 무손실 근거**: analyze 항목마다 DP 1회분이다. 회의 (W 약 1만)에서 약 1 s와 100 MB의 일시 메모리, quick 회의에서는 수십 ms이다. (정적 추정) / 동일한 두 열에 대해 `word_errors`는 total 0, rate 0.0을 돌려준다. 다른 경우에는 기존 경로 그대로이다.

#### DEV-17 · run_asr 재개: 잘린 마지막 줄이 있으면 JSONDecodeError로 죽거나 레코드가 붙어 깨진다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 correctness-bug · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `bench/run_asr.py:281-286,304-316; bench/score_asr.py:49`
- **내용**: 재개 시 `done = {json.loads(line)["id"] for line in args.output.read_text(...).splitlines()}`로 모든 줄을 해석한다. 세션의 레코드는 루프에서 쓰고 세션 끝에 한 번 flush하므로, 쓰는 도중 프로세스가 죽으면 (버퍼가 차서 일부만 나간 경우) 마지막 줄이 잘릴 수 있다. 그러면 재개가 예외로 멈추고, 빈 줄만 있어도 `json.loads('')`가 실패한다. 잘린 줄 뒤에 append하면 개행 없이 붙어 score_asr.read_records (49행)도 실패한다. → 기존 파일을 읽을 때 줄마다 `json.loads`를 try하고, 해석되지 않는 마지막 줄은 버린 뒤 파일을 유효한 줄 + 개행으로 다시 쓰고 (임시 파일 후 `os.replace`) append를 시작한다. 중간 줄이 깨졌으면 지금처럼 오류로 멈춘다. 빈 줄은 건너뛴다.
- **효과와 무손실 근거**: 시간 이득은 없다. 수 시간짜리 벤치 (Tamil FLEURS 약 6.5 h/side [R151])가 중단 뒤 재개에 실패해 처음부터 다시 도는 경우를 막는다. 발생 확률은 낮다 (쓰기 창이 짧다). (정적 추정) / 온전한 파일에서는 읽는 id 집합과 이후 동작이 지금과 같다. 잘린 줄의 발화는 `done`에 없으므로 그 세션이 다시 돌아 같은 레코드를 쓴다.

#### DEV-18 · ab_run의 child 추적 스레드가 5 ms마다 전체 프로세스 snapshot을 Python 루프로 훑는다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 dev-loop · 분석가 신뢰도 low · **검증 미완**
- **위치**: `ops/msi/tests/opt/ab_run.py:211-237`
- **내용**: `follow`는 child stage가 시작된 뒤 최대 10초 (또는 child 종료까지) `time.sleep(0.005)` 간격으로 `kids()`를 호출한다. `kids()`는 `CreateToolhelp32Snapshot` 후 시스템의 모든 프로세스를 `Process32NextW`로 하나씩 ctypes 호출하는 Python 루프이다 (초당 최대 200 snapshot x 프로세스 수백 개). 이 스레드는 측정 대상 프로세스 안에서 GIL을 나눠 쓰며, child가 있는 arm (new12 이후)의 STT 단계 시작 구간 (Whisper load, detection)에만 존재한다. → 간격을 0.005 s에서 0.1 s로 늘린다. venv launcher가 띄운 기본 인터프리터는 child의 수명 내내 살아 있으므로 첫 0.1-0.2 s 안에 잡으면 된다 (handle은 열어 두고 peak는 끝에서 읽는다). 더 줄이려면 child 시작 뒤 0.2 s와 1 s에 두 번만 확인한다.
- **효과와 무손실 근거**: 측정 필요. 정적 추정으로 snapshot 한 번이 0.3-0.5 ms의 Python / ctypes 시간이면 최대 10초 동안 코어 하나의 6-10 %이고, 주 스레드에 주는 지연은 0.1 s 안팎 이하이다. harness가 child 있는 arm에만 얹는 비대칭 부하를 없앤다. (측정 필요) / 측정 스레드의 polling 주기만 바뀐다. 제품 코드와 출력은 무관하다.

#### DEV-19 · score_meeting.score의 작은 중복: overlapped 합을 두 번 계산하고 DER 4회가 가설 activity를 다시 만든다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `bench/score_meeting.py:99-103,108-111,127-129; src/audioanalizer/evaluation/metrics.py:145-152,167-170`
- **내용**: `sum(map(overlapped, dels))`가 127행과 128행에서 두 번 실행되고 129행은 모든 R에 대해 다시 부른다 (호출 2·|dels| + W_r회, 각각 15초 창을 generator로 훑는다). `diarization_errors`는 (segments, words) x (collar 0, 0.25)로 4번 불리며 매번 같은 `hyp_segs`의 `_activity`와 화자 정렬, `frames` 계산을 반복한다. → `ov = [overlapped(k) for k in range(len(R))]`를 한 번 만들고 `n_ov_del = sum(ov[i] for i in dels)`를 두 필드에 쓴다. DER 쪽은 그대로 두거나 (작다), `diarization_errors`에 collar 목록을 받아 activity를 공유하는 내부 함수 하나를 둔다 (참조 종류별 2회 -> 1회).
- **효과와 무손실 근거**: W 약 1만 회의에서 overlapped 호출이 약 1.2만 회에서 1만 회로 줄고 DER activity 구성이 8회에서 4회로 준다. 합계 약 0.05-0.2 s / 회의 (정적 추정)이다. (정적 추정) / 같은 순수 함수의 같은 인자 결과를 재사용한다. 합은 bool의 정수 합이라 순서와 무관하다.

#### DEV-20 · score_asr가 각 레코드를 두 번 정규화한다 (발화별 + 세션별), ab_compare는 같은 참조를 arm마다 다시 정규화한다
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `bench/score_asr.py:104-107,116-119,132; ops/msi/tests/opt/ab_compare.py:113-114`
- **내용**: `score_file`은 레코드마다 `scoring_units(reference)`, `scoring_units(hypothesis)`를 계산하고 (116-119행), 132행의 `session_errors`가 같은 레코드의 두 텍스트를 다시 정규화한다 (104-107행). ab_compare의 `per_utterance(pa)`, `per_utterance(pb)`는 두 arm에 공통인 참조 문장을 각각 정규화한다. 영어는 Whisper 정규화기라 문장당 비용이 가장 크다. → `score_file`이 `(ref_units, hyp_units)`를 레코드와 나란히 보관해 `session_errors(recs, english, units=...)`에 넘긴다 (None이면 지금처럼 계산). ab_compare에서는 DEV-11의 `lru_cache`로 감싼 정규화기를 `per_utterance`에도 넘겨 두 번째 arm의 참조가 조회가 되게 한다.
- **효과와 무손실 근거**: 정규화 호출이 score_file에서 4U -> 2U, ab_compare에서 4U -> 3U (가설이 같으면 2U)로 준다. 영어 300발화 집합에서 0.1 s 안팎, full suite 전체에서 수 초 이하이다 (정적 추정). (정적 추정) / 같은 문자열에 대한 같은 정규화 결과를 재사용한다. lru_cache 쪽은 정규화기의 순수성 가정 (DEV-11과 같은 테스트)에 기댄다.

#### FTS-18 · ecapa_finetune: 어떤 step도 원본을 넘지 못한 경우 test set을 같은 가중치로 두 번 채점한다. dev fbank도 평가마다 다시 계산한다
- **등급**: 영향 C · 정확성 E1 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `scripts/finetune/ecapa_finetune.py:379-388; scripts/finetune/ecapa_finetune.py:259-279; scripts/finetune/ecapa_finetune.py:365-366`
- **내용**: `best[2] is None`이면 `new.load_state_dict(base.state_dict())`를 한 뒤 `lp_a, lp_b = score(base, te_wav), score(new, te_wav)`로 같은 가중치에 test 전체를 두 번 통과시킨다. `score()`는 eval_every마다 dev clip의 `feats(w)`(STFT + fbank + 정규화)를 다시 계산한다. 이 값은 가중치와 무관하게 일정하다. → `best[1] == 0`이면 `lp_b = lp_a.copy()`로 대신한다. dev에 대해서는 첫 `score` 때 batch별 feature를 CPU에 보관하고(float32) 이후 평가에서는 `.to(dev)`만 한다. VRAM에는 두지 않는다.
- **효과와 무손실 근거**: 개선이 없던 실행에서 test 통과 한 번(최대 9,600 clip)이 줄어든다. dev feature 재계산은 평가 시간의 작은 몫이다. 둘 다 측정 필요. (정적 추정) / 같은 가중치와 같은 입력의 forward는 같은 값을 낸다(GPU kernel의 결정성 전제). cache한 feature는 같은 연산의 저장값이다.

#### FTS-19 · lora_export --check가 fp32 base를 한 번 더 읽어 다시 merge한다. 가중치 직접 비교가 더 싸고 더 강하다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 redundant-work · 분석가 신뢰도 high · **검증 미완**
- **위치**: `scripts/finetune/lora_export.py:61-63; scripts/finetune/lora_export.py:87-88; scripts/finetune/lora_export.py:102-135`
- **내용**: main이 만든 merge 모델(`model`, fp16)이 `check()` 동안 살아 있는데도 `check`는 base를 fp32로 다시 load하고(약 3 GB) 다시 merge한 뒤 cast해서 greedy decode를 비교한다. 비교 대상은 N개 clip의 문자열뿐이라 저장과 load의 왕복이 가중치를 보존했는지는 간접적으로만 본다. → `check(args, kw, merged=model)`로 넘겨서 다시 load하고 merge하는 일을 없앤다. 여기에 저장된 폴더를 load한 state_dict와 `merged.state_dict()`의 모든 텐서를 `torch.equal`로 비교하는 단계를 추가한다(GPU 불필요). 파이프라인 loader 확인과 decode 비교는 그대로 둔다.
- **효과와 무손실 근거**: export 한 번당 fp32 base load + merge + cast를 약 5-15 s 줄인다(측정 필요). export 자체가 드물어서 C이다. (정적 추정) / 넘겨받는 모델은 check가 다시 만들던 것과 같은 산술(fp32 merge 후 cast)의 결과이다.

#### FTS-21 · accent_label이 같은 accents 문자열에 대해 행마다 정규화와 정규식을 다시 돌린다. ecapa_finetune은 train split을 두 번 읽는다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 caching · 분석가 신뢰도 high · **검증 미완**
- **위치**: `scripts/finetune/ecapa_head.py:124-134; scripts/finetune/ecapa_head.py:165-170; scripts/finetune/cv_accent_subset.py:77-78; scripts/finetune/ecapa_finetune.py:220; scripts/finetune/ecapa_finetune.py:250`
- **내용**: `accent_label(field, locale)`은 호출마다 NFC 정규화, lower, 그리고 (en) 16개 부분문자열 검사 또는 (fr/de/es) '|' 조각마다 정규식 4-10개를 실행한다. cv_accent_subset은 validated의 모든 행에, `targets()`는 모든 record에 이를 부르는데 서로 다른 accents 값은 수천 개 수준이다. ecapa_finetune의 --locale 경로는 train.jsonl 읽기와 `targets()`를 220행과 250행에서 두 번 한다. → `accent_label`에 `functools.lru_cache(maxsize=None)`를 붙인다(순수 함수이고 인자는 str 두 개). ecapa_finetune 220행의 결과를 재사용하려면 250행에서 후보 label index를 최종 label index로 다시 매핑한다.
- **효과와 무손실 근거**: 행 수 × 약 2-15 µs이다. validated 180만 행이면 4-25 s이고 그 외에는 1 s 미만이다. 수십 분짜리 pass에 비하면 작다. (정적 추정) / 순수 함수의 반환값을 인자를 key로 재사용한다.

#### DEV-21 · run_asr의 작은 비용: float32 재복사, 단어별 선형 owner 탐색, 표본 전체의 상주
- **등급**: 영향 C · 정확성 E1 · 공수 S · 우선순위 P2 · 분류 memory-ram · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `bench/run_asr.py:122-126,197,211-215,271`
- **내용**: `join`의 `audio.astype(np.float32)`는 이미 float32인 발화를 한 번 더 복사한다 (세션 600 s면 일시 +38 MB). `assign`의 `owner`는 단어마다 `for k, (s, e) in enumerate(spans)`로 선형 탐색한다 (세션당 W x U 약 10만 회, 십수 ms). `load_items`는 표본의 디코드된 오디오 전체를 리스트로 끝까지 보유한다 (U x 길이 x 64 KB/s: quick에서는 약 20-25 MB, limit 없는 LibriSpeech 5.4 h면 약 1.2 GB). → (1) `astype(np.float32, copy=False)`로 바꾼다. (2) `owner`는 그대로 두거나, 창 하한 `s_k - GAP/2` 배열에 `bisect_right`로 후보 k를 찾고 k-1, k 순서로 원래 조건을 검사해 '처음 만족하는 k' 의미를 지킨다 (인접 창 경계가 부동소수점 반올림으로 1 ulp 겹치거나 벌어질 수 있어 조건 검사와 `argmin` fallback은 유지한다). (3) 큰 limit용으로는 세션을 넘긴 뒤 그 발화의 오디오 참조를 놓는다 (`group`의 audio를 None으로).
- **효과와 무손실 근거**: (1) 세션당 복사 38 MB 1회 제거, (2) 세션당 십수 ms, (3) 표본이 큰 벤치에서만 RAM이 세션 하나 크기로 줄어든다. quick suite에서는 모두 미미하다. (정적 추정) / (1)과 (3)은 같은 값의 복사와 수명만 바뀐다. (2)는 같은 조건식을 같은 우선순위로 검사해야 같으며 경계 동점은 테스트로 증명한다.

#### FTS-17 · 같은 archive를 cv_prepare와 cv_accent_subset(및 --eval-from 재실행)이 각각 전부 다시 훑는다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 io · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `scripts/finetune/cv_prepare.py:181-199; scripts/finetune/cv_accent_subset.py:167-186`
- **내용**: 두 스크립트 모두 `have = {p.name for p in clips.iterdir()}`로 자기 출력 폴더만 보고, 없는 clip은 archive의 stream pass로 찾는다. 같은 언어의 다른 출력 폴더(cv27/<locale>, cv27acc/<locale>, cv27acc-all/<locale>)에 같은 mp3가 이미 있어도 수십 GB를 다시 inflate한다. → `--clips-from DIR`(반복 가능)를 추가한다. archive pass 전에 `todo` 중 그 폴더들의 clips/에 있는 파일을 `.part`로 복사한 뒤 rename해서 채우고, `todo`가 비면 pass를 건너뛴다. 남으면 지금처럼 pass를 돌되 `todo`가 비는 즉시 끝난다.
- **효과와 무손실 근거**: 겹침이 전부이면 archive pass 하나가 통째로 없어진다(시간은 MSI 로그의 `clips written ... in N s` 줄에 있다). 겹침이 일부이면 pass가 그만큼 일찍 끝날 수 있다. 측정 필요. (측정 필요) / 같은 archive에서 나온 같은 이름의 member는 바이트가 같다. 복사본도 같다.

#### FTS-20 · whisper_lora의 resume은 중단 없는 실행을 재현하지 못한다(window seed에 pos, torch RNG 미저장). epoch 경계의 남은 gradient가 다음 step에 섞인다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 correctness-bug · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `scripts/finetune/whisper_lora.py:137; scripts/finetune/whisper_lora.py:382; scripts/finetune/whisper_lora.py:386; scripts/finetune/whisper_lora.py:399-404; scripts/finetune/whisper_lora.py:323-330`
- **내용**: `WindowSet(train_clips, windows[pos:], ..., args.seed + epoch * 7919 + pos)`와 `Random(self.seed * 1_000_003 + k)` 때문에 resume 뒤에는 무음 간격(0.2-0.6 s)이 중단 없는 실행과 달라진다. checkpoint에는 torch의 CPU와 CUDA RNG 상태가 없어서 dropout mask도 달라진다. 또 epoch의 micro-batch 수가 accum의 배수가 아니면 남은 `.grad`가 지워지지 않은 채 `micro = 0`으로 다음 epoch가 시작되어, 그 step은 accum보다 많은 micro-batch의 합을 1/accum으로만 나눈 gradient를 쓴다. → (a) dataset에 전체 window list와 offset을 주고 rng를 `Random((args.seed + epoch * 7919) * 1_000_003 + (pos + k))`로 한다. pos = 0이면 지금과 같은 수열이다. (b) checkpoint에 `torch.get_rng_state()`와 `torch.cuda.get_rng_state_all()`을 저장하고 resume 때 복원한다. (c) 남은 gradient 문제는 `micro`를 epoch에 걸쳐 이어 가는 방식으로 고칠 수 있으나 궤적이 바뀌므로 별도의 A/B로만 채택한다.
- **효과와 무손실 근거**: 속도 이득은 없다. 결정성(aspect 5)이 개선되어 resume한 실행이 중단 없는 실행과 같은 window와 mask를 본다. (정적 추정) / (a)와 (b)는 중단 없는 실행의 수열을 바꾸지 않는다(pos = 0에서 식이 같고, RNG 저장은 읽기만 한다). (c)는 E3라서 기본 제안에서 뺐다.

#### FTS-23 · Clips.items가 clip마다 Python int list를 들고 있고, DataLoader를 만들 때마다 worker로 pickle된다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 data-structure · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `scripts/finetune/whisper_lora.py:79; scripts/finetune/whisper_lora.py:96; scripts/finetune/whisper_lora.py:141-145; scripts/finetune/whisper_lora.py:382-385`
- **내용**: `self.items`는 (path, list[int], dur, lang) tuple의 list이다. 20만 clip이면 token id가 Python int 객체 수백만 개가 된다. Windows spawn에서는 dataset이 epoch마다 worker 4개에, 평가마다 worker 2개에 pickle되어 복사된다(`persistent_workers=False`). → token id를 clip별 `numpy.int32` 배열(또는 이어 붙인 배열 하나 + offset)로 보관하고 `__getitem__`에서 `ids.extend(tids.tolist())`로 쓴다. FTS-09의 npz cache와 같은 형태이므로 함께 넣는다.
- **효과와 무손실 근거**: 측정 필요. 정적 추정으로 20만 clip에서 프로세스당 약 150-250 MB -> 약 30 MB이고 worker 4개에 곱해진다. pickle 시간도 준다. 작은 언어에서는 무의미하다. (정적 추정) / 같은 정수 값을 다른 container에 담는다. `.tolist()`가 Python int로 되돌리므로 collate 입력이 같다.

#### FTS-05 · whisper_eval이 채점하는 merge 모델(fp16 base에 merge)과 lora_export가 내보내는 모델(fp32 base에 merge 후 fp16)은 비트가 다르다
- **등급**: 영향 C · 정확성 E3 · 공수 S · 우선순위 P3 · 분류 correctness-bug · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `scripts/finetune/whisper_eval.py:139-144; scripts/finetune/lora.py:116-118; scripts/finetune/lora_export.py:61-63; scripts/finetune/lora_export.py:127-129; src/audioanalizer/pipeline/stages/stt_models.py:1560`
- **내용**: whisper_eval은 `M.Whisper.load`(CUDA에서 fp16)로 올린 모델에 `merge_adapter_file`을 적용하므로 가중치가 round16(round16(W) + delta)이다. lora_export는 fp32 base에 merge한 뒤 cast하므로 round16(W + delta)이다. `--if-better`의 판정 근거(compare JSON)는 앞의 모델에서 나오고 파이프라인에 들어가는 것은 뒤의 모델이다. `--check`는 export와 같은 경로(fp32 merge 후 cast)끼리만 비교하므로 이 차이를 보지 못한다. → whisper_eval의 `--adapter` 경로를 export와 같은 산술로 맞춘다: fp32 base를 CPU에 올려 merge한 뒤 fp16으로 cast하고, 그 state를 `M.Whisper.load`가 만든 모델의 가중치에 복사한다(pipeline decoder 구성은 그대로). 또는 export 후 `whisper_eval --base <export 폴더>`로 다시 채점한 compare를 채택 근거로 삼는다.
- **효과와 무손실 근거**: 속도 이득은 없다. 채택 판정이 실제 배포 가중치의 점수가 된다. 정적 추정으로 delta가 0이 아닌 가중치의 약 1/4이 fp16 1 ulp 차이가 난다. 측정 필요: 다른 원소 수와 test set에서 hyp가 달라지는 clip 수. (측정 필요) / adapter 쪽 평가 모델의 가중치가 바뀌므로 hyp와 점수가 달라질 수 있다. 달라진 뒤의 값이 export된 모델의 값이라서 방향은 더 정확한 쪽이다.

#### FTS-22 · 학습과 추출 루프의 step별 host 동기화와 반복 복사(.item(), .cpu(), 재업로드, Python bootstrap 루프)
- **등급**: 영향 C · 정확성 E2 · 공수 S · 우선순위 P3 · 분류 other · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `scripts/finetune/whisper_lora.py:393; scripts/finetune/whisper_lora.py:396; scripts/finetune/whisper_lora.py:401; scripts/finetune/ecapa_finetune.py:358-359; scripts/finetune/ecapa_embed.py:199-200; scripts/finetune/ecapa_head.py:266-272; scripts/finetune/ecapa_head.py:185-188; scripts/finetune/lora.py:39; scripts/finetune/lora.py:94; scripts/finetune/whisper_lora.py:267; scripts/finetune/whisper_lora.py:381`
- **내용**: whisper_lora는 micro-batch마다 `loss.item()`, step마다 `clip_grad_norm_(...).item()`으로 GPU를 기다린다(값은 log_every마다만 쓴다). ecapa_finetune은 step마다 `ce.item()`과 `kl.item()`을 부른다. ecapa_embed는 batch마다 `.cpu()`를 두 번 한다. ecapa_head.predict는 평가마다 dev embedding을 float32로 바꿔 다시 올린다. `cluster_bootstrap`은 1000회 Python 루프이다. `load_into`는 곧 덮어쓸 `lora_a`를 384번 kaiming 초기화한다. epoch 0의 `pack`은 두 번 계산된다. → loss와 grad norm은 GPU 텐서로 누적하다가 로그 step에서만 `.item()`을 한다(누적 순서는 유지). ecapa_head는 `x_dv`를 한 번만 장치에 올린다. `cluster_bootstrap`은 `rng.integers(0, G, (n, G))` 한 번으로 뽑는다. `inject`에 `init=False`를 두어 `load_into`에서 초기화를 건너뛴다. epoch 0은 `win0`을 재사용한다.
- **효과와 무손실 근거**: 각각 ms에서 초 단위이다. GPU에 묶인 루프라서 `.item()` 제거로 step이 빨라지지는 않을 것으로 본다. 측정 필요. (정적 추정) / loss를 float64 Python 합 대신 GPU의 fp32로 누적하면 로그 값이 반올림 수준에서 달라질 수 있다(가중치는 그대로). 나머지 항목은 E0 또는 E1이다. bootstrap의 가중합은 정수 값이라 순서와 무관하고, 난수는 같은 bit stream에서 나오는지 테스트한다.

## 6.14 OS · 하드웨어 · 런타임 설정

### 6.14.1 알고리즘 분석

**[LOS] OS · 하드웨어 · 런타임 설정**

**LOS: OS / 하드웨어 / 런타임 구성**

이 단위는 알고리즘이 아니라 실행 환경을 다룬다. 출력은 그대로 두고 벽시계 시간만 흔드는 요소가 무엇인지, 코드가 그 요소를 어디서 고정하고 어디서 방치하는지를 본다.

**프로세스 구조.** 한 번의 실행은 프로세스 3-4개다. `audioanalizer.exe` 스텁 → venv의 `python.exe` 재지정기 → 기본 인터프리터(pyproject.toml:75-76, 레지스트리 j17b#18)이고, 화자 분리된 60초 이상 오디오에서는 prosody 자식이 더해진다(`_child_stage.py:59-61`: `sys.executable`, BELOW_NORMAL, 파이프로 오디오 O(T) 바이트). 원격 래퍼 `analyze_on_msi.ps1`은 실행마다 ssh 3회 + scp 4-5회를 열고 코드 전체를 tar로 다시 보낸다.

**스레드.** `dsp.cpu_threads()`(dsp.py:69-76)는 환경 변수가 없으면 min(4, CPU/2)이고 MSI에서 4다. 이 값이 `run_blocks`(dsp.py:79-92, 호출마다 풀 생성), Silero 전단 풀(`_silero_batch.py:70-81`, 프로세스 수명), prosody 화자 풀(prosody.py:158)의 크기다. torch 쪽은 `silero_vad` import(vad.py:98, 153)가 `torch.set_num_threads(1)`을 프로세스 전체에 남기며(레지스트리 1.4, 6절 20번), src에는 이를 명시하거나 되돌리는 코드가 없다(grep 0건). GPU 모드에서 그 뒤의 CPU torch 연산은 pyannote fbank 0.36-0.39 s[R61], Whisper feature 0.2 s[R70] 정도라 영향이 작다. CPU 전용 모드에서는 모든 모델이 intra-op 1스레드로 돈다. numpy / scipy의 OpenBLAS 풀은 코드가 제어하지 않는다. BLAS를 타는 곳은 `voice_quality._sinc_peak`(208행)과 모델 없는 diarization의 `spec @ fb.T`, `Z @ C.T`(560-562, 782행)이다. 노트북 프로파일에서 prosody의 BLAS 호출은 작고 많아(60분에 `_sinc_peak` 17,889회 1.57 s, `np.correlate` 440,593회) 과다 구독의 근거는 없다.

**GPU 메모리.** 6 GB 카드에서 피크는 4.84 GB다. Windows(WDDM)는 예약이 전용 메모리를 넘으면 실패 대신 공유 메모리로 넘긴다. 이때 PyTorch 할당기의 "실패하면 캐시를 회수하고 재시도" 경로가 돌지 않으므로, 코드는 `_trim_cuda_cache`(stt_models.py:191-205, 예약 - 할당 > 512 MiB이면 empty_cache)와 단계별 empty_cache(runner.py:59, diarization.py:822, stt.py:2248)로 수동 보정한다. spill을 감지하거나 기록하는 코드는 없고, `PYTORCH_CUDA_ALLOC_CONF`, 메모리 상한, CUDA 대기 정책 설정도 없다(grep 0건).

**열.** README.md:199-206 기준 14분 회의가 팬 모드에 따라 12분 또는 4.9분이다(2.4배). 캠페인 내내 카드는 86-87 C, SM 1477-1732 / 2100 MHz였고 라운드 안에서 약 9 % 표류한다(레지스트리 1.3). 저장소의 ops / scripts / bench / tests 아래 .ps1, .py에는 nvidia-smi, clocks, throttle 문자열이 없다(grep). 실행 전 점검도 실행별 클럭 기록도 없다. 이 단위에서 가장 큰 단일 요인이다.

**I/O.** 임시 mp3는 `tempfile.TemporaryDirectory`(ingest.py:51), 즉 %TEMP%에 쓰고 곧바로 다시 읽는다. O(T) 쓰기 + 읽기이고 OneDrive 밖이다. 결과 JSON은 `write_text` 한 번이며 원자적이지 않다(cli.py:59). 가중치는 `_fastload._read`(283-326행)가 16 MiB 핀 버퍼 2개로 readinto한 뒤 비동기로 GPU에 복사한다. 가중치 합계는 약 17.3 GiB이고, DiCoW는 디스크에 fp32(3.32 GiB)로 있어 load마다 fp16으로 바뀐다.

**복잡도.** 이 단위의 비용은 상수(프로세스 생성, 연결 수)이거나 O(T)(파이프, mp3, 가중치 바이트)이고 초선형 항은 없다. 열 상태는 모든 GPU 단계에 곱셈 인자(1.2-2.4배)로 걸린다.

**측정 가능성.** `ab_run.py`는 타이머 전에 torch를 import하므로 시작 비용을 보지 못한다(레지스트리 1.4). OS 수준 항목은 `cli_wall.ps1`로 재야 한다. 그 잡음이 약 2 s이므로 0.5 s 미만 항목은 구성 요소 타이머(-X importtime, Defender 성능 기록, 프로세스 CPU 시간, GPU 클럭 로그)가 있어야 판정할 수 있다.

### 6.14.2 후보 요약표

| ID | 제목 | 상태 | 영향 | 정확성 | 공수 | 우선순위 | 기대 효과 |
|---|---|---|---|---|---|---|---|
| LOS-01 | analyze_on_msi.ps1에 GPU 열 / 클럭 / 경쟁 작업 / 전원 사전 점검과 실행 후 기록이 없다 | 채택 후보(검증 미완) | S | E0 | S | P0 | 점검 자체는 시간을 줄이지 않는다. throttle 상태를 실행 전에 알려 12분 대 4.9분(14분 회의, README.md:199-205)의 차이, 곧 실행당 약 7분을 피하게 한다. 경쟁 GPU 작업으로 인한 spill(0.12-0.19배 속도… |
| LOS-03 | 벤치 하니스가 GPU 클럭 / 온도를 기록하지 않아 열 표류(약 9 %)가 1 % 미만 판정을 덮는다 | 채택 후보(검증 미완) | A | E0 | S | P0 | 제품 속도는 그대로다. 측정 잡음의 가장 큰 성분(라운드 안 클럭 표류 약 9 %, 기계 상태 약 10 %, 레지스트리 1.3)을 관측 변수로 바꾼다. 0.5 s 미만 이득을 더 적은 라운드로 판정할 수 있고, new20의 80 → 75 s 불일치(… |
| LOS-04 | WDDM 공유 메모리 spill이 조용히 일어난다: 감지 카운터와 벤치용 '넘기지 말고 실패' 상한이 없다 | 채택 후보(검증 미완) | A | E0 | S | P0 | 정상 실행의 속도는 그대로다. spill된 실행(5-8배 느림)을 즉시 드러낸다. 상한을 켜면 캐시 회수가 자동으로 돌아 일부 spill을 피할 수 있다. 헤드룸은 피크 4836 MB 대 전용 최대 5994 MB에서 torch 밖 사용분을 뺀 값인데… |
| LOS-05 | analyze_on_msi.ps1이 실행마다 연결 7-8개를 열고 코드 전체를 다시 동기화한다 | 채택 후보(검증 미완) | A | E0 | M | P0 | 연결 3-4개가 줄어든다. 연결 하나에 SSH 핸드셰이크와 원격 PowerShell 시작으로 0.3-1 s가 든다고 보면 사용자가 체감하는 종단 시간에서 1-4 s다(추정, 측정 필요). 코드가 바뀌지 않은 실행의 tar 왕복 시간도 더해진다. 분석… |
| LOS-06 | prosody 자식에게 오디오를 파이프로 복사한다: 긴 파일에서 오디오만큼의 RAM이 한 벌 더 든다 | 채택 후보(검증 미완) | A | E0 | M | P0 | 실제 물리 RAM이 오디오 한 벌만큼 준다: 5분에 19 MB, 100분에 384 MB(float32 가정). 파이프 전송(100분에 수백 ms, 작성 스레드)도 없어진다. 단 하니스가 프로세스별 working set을 더하면 공유 페이지가 양쪽에 … |
| LOS-02 | CPU 전용 모드에서 silero import의 set_num_threads(1)이 모든 모델 단계를 1스레드로 묶는다 | 채택 후보(검증 미완) | S | E3 | S | P1 | 측정 필요. GEMM / convolution이 지배하는 모델 추론은 물리 코어 6개에서 1스레드보다 몇 배 빠를 것으로 본다. MSI에서 `device: cpu`로 quick suite의 한 항목(예: fleurs_en_us)을 N=1과 N=6으로… |
| LOS-08 | Defender 실시간 검사가 import / 프로세스 시작 / 임시 mp3에 주는 비용이 측정된 적이 없다 | 채택 후보(검증 미완) | B | E0 | S | P1 | 측정 필요. 상한은 위 세 수치의 합(약 8 s)의 일부다. 검사 몫이 작게 나오면 이 항목은 닫는다. |
| LOS-09 | CUDA 동기화 대기가 기본 spin 정책이면 STT 내내 코어 하나가 헛돌며 열을 보탠다(실험 항목) | 채택 후보(검증 미완) | B | E0 | S | P1 | 측정 필요. 효과는 두 방향이다. CPU 시간이 수십 초 줄고 열이 줄어 GPU 클럭이 오를 수 있다. 반대로 동기화마다 깨어나는 지연이 붙는다. launch에 묶인 language ID(14 ms window에 동기화 4회)에서는 수 % 느려질 수… |
| LOS-07 | DiCoW가 디스크에 fp32(3.32 GiB)로 있어 load마다 두 배를 읽고 fp16으로 바꾼다 | 채택 후보(검증 미완) | B | E1 | M | P2 | 읽는 양이 3.32 → 1.66 GiB로 준다. DiCoW load 1.10 s 가운데 읽기와 전송 몫이 절반쯤 줄어 회의에서 0.2-0.4 s로 추정한다(측정 필요). 페이지 캐시 점유는 1.66 GiB 줄고 load 중 fp32 텐서가 잠깐 GP… |
| LOS-10 | torch intra-op 1스레드가 silero import의 부작용으로만 유지된다: 명시적 고정과 회귀 테스트가 없다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 속도 이득은 없다. 의존성을 올릴 때 출력이 조용히 바뀌는 경로 하나를 막는다(결정성). |
| LOS-11 | 긴 무인 실행 중 Windows 절전을 막는 요청이 없다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 정상 실행의 시간은 그대로다. 절전으로 실행이 멈추거나 깨어난 뒤 CUDA 오류로 죽는 경우를 없앤다. 그 경우의 손실은 실행 전체다. |
| LOS-14 | 결과 JSON을 제자리에 한 번에 쓴다: 중단되거나 동기화 프로그램이 읽으면 잘린 파일이 남는다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 속도 변화는 없다(rename 한 번). 부분 파일이 보이는 경우를 없앤다. |
| LOS-15 | 노트북의 저장소가 OneDrive 안에 있어 __pycache__와 묶음 파일이 동기화 대상이 된다 | 채택 후보(검증 미완) | C | E0 | XS | P2 | 측정 필요. 노트북 개발 루프에만 해당한다. 동기화 업로드와, 동기화 프로그램이 파일을 잡고 있는 동안의 쓰기 지연이 줄어든다. 파이프라인 수치에는 영향이 없다. |
| LOS-13 | 자식 프로세스와 CLI 진입이 venv 재지정기 / exe 스텁을 한 단계씩 더 거친다 | 채택 후보(검증 미완) | C | E0 | S | P2 | 프로세스 생성 한 단계마다 10-50 ms로 추정한다(측정 필요). 자식 쪽은 임계 경로 밖이고 CLI 쪽은 벽시계에 그대로 든다. 피크 RAM 계측이 단순해지는 것이 부수 이득이다. |
| LOS-12 | 드라이버 / OS 토글(전원 관리 모드, HAGS, 할당기 설정)의 영향이 한 번도 A/B되지 않았다 | 채택 후보(검증 미완) | C | E0 | M | P3 | 측정 필요. 방향조차 미리 말할 수 없다. 최대 성능 모드는 burst 사이의 클럭 하강을 막지만 열을 더 내 throttle을 앞당길 수 있다. |

상태별: 채택 후보(검증 미완) 15 (합계 15)

### 6.14.3 채택 후보 상세 (영향 S · A · B)

#### LOS-01 · analyze_on_msi.ps1에 GPU 열 / 클럭 / 경쟁 작업 / 전원 사전 점검과 실행 후 기록이 없다
- **등급**: 영향 S · 정확성 E0 · 공수 S · 우선순위 P0 · 분류 config-ops · 분석가 신뢰도 high · **검증 미완**
- **위치**: `scripts/second_pc/analyze_on_msi.ps1:46-47; scripts/second_pc/analyze_on_msi.ps1:86-98; README.md:199-206`
- **현재 동작**: 래퍼는 MSI의 상태를 보지 않고 바로 분석을 시작하고, 끝나면 `analyze exit N after S s`만 출력한다(96행). README는 같은 14분 회의가 기본 팬 설정에서 12분(SM 210-1050 / 2100 MHz), Cooler Boost에서 4.9분이라고 적는다. 러너의 GPU 작업이 함께 돌면 Windows가 GPU 메모리를 페이징해 둘 다 거의 멈춘다(레지스트리 1.4). 86행의 안내문 "a 14-min video took 12 min"은 throttle된 경우의 수치다.
- **제안**: 47행의 mkdir 단계(기존 ssh 연결) 안에서 `nvidia-smi --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,power.draw,memory.used --format=csv,noheader`, `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader`, `(Get-CimInstance Win32_Battery).BatteryStatus`, `powercfg /getactivescheme`를 실행한다. 다른 compute 프로세스가 있거나, memory.used가 약 500 MB를 넘거나, AC 전원이 아니거나, 유휴 온도가 높으면 WARN 줄을 출력한다. 기본은 경고만 하고 `-Strict`일 때만 중단한다. 96행 출력 옆에 같은 GPU 줄을 한 번 더 찍어 실행별 클럭 / 온도 기록을 남긴다. 필드 이름은 드라이버에 따라 `clocks_event_reasons.*`일 수 있으므로 `--help-query-gpu`로 확인한다. Cooler Boost 자동화는 제안하지 않는다. 공식 CLI가 없고 EC 쓰기 도구는 커널 드라이버가 필요해 보안 수준을 낮춘다. 경고를 본 사용자가 손으로 켜는 방식만 무손실이다.
- **기대 효과**: 점검 자체는 시간을 줄이지 않는다. throttle 상태를 실행 전에 알려 12분 대 4.9분(14분 회의, README.md:199-205)의 차이, 곧 실행당 약 7분을 피하게 한다. 경쟁 GPU 작업으로 인한 spill(0.12-0.19배 속도, 레지스트리 1.4)도 미리 잡는다. 추가 비용은 분석 타이머 밖의 nvidia-smi 호출 2-3회(각 0.1-0.3 s 추정)다. (근거 유형: 로그 실측)
- **무손실 근거**: 분석 프로세스 밖에서 상태만 읽는다. 파이프라인의 입력, 연산, 순서는 그대로다.
- **잃을 수 있는 것**: 출력 손실은 없다. Cooler Boost를 켜면 소음과 팬 마모가 생기며 이는 사용자가 정할 운영 선택이다(R40과 같은 성격). nvidia-smi가 PATH에 없으면 점검을 건너뛰도록 try로 감싸야 한다.
- **검증 방법**: `-Config configs\model_free.yaml`로 래퍼를 돌려 결과 JSON이 이전과 바이트 단위로 같은지 본다. 다른 GPU 프로세스를 띄운 상태에서 WARN이 나오는지 확인한다. Measure-Command로 사전 점검 단계의 추가 시간을 잰다.
- **선행 기록**: R40(전원 / 냉각은 사용자 설정, 장점 판단은 유보), 6절 26번, 1.4 Thermal. 실행 전 점검과 실행별 기록은 레지스트리에 없다.

#### LOS-03 · 벤치 하니스가 GPU 클럭 / 온도를 기록하지 않아 열 표류(약 9 %)가 1 % 미만 판정을 덮는다
- **등급**: 영향 A · 정확성 E0 · 공수 S · 우선순위 P0 · 분류 dev-loop · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `ops/msi/tests/opt/ab_run.py; ops/msi/tests/opt/cli_wall.ps1; ops/msi/tests/opt/ab_compare.py`
- **현재 동작**: 세 파일은 본문을 읽지 않았고, 저장소의 ops / scripts / bench / tests 아래 .ps1, .py를 nvidia-smi, clocks, temperature.gpu, throttle로 grep해 0건임을 확인했다. 레지스트리 1.3은 "the card's clocks drop over the rounds, about 9 %, so the order of the ways inside a round decides more than the way"라고 적는다. 판정은 80 s 항목에서 0.3-0.7 s(1 % 미만) 차이를 다루며 교대 arm 3-4라운드에만 의존한다.
- **제안**: 항목마다 타이머 밖에서 표본기 프로세스 `nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,clocks_throttle_reasons.active,power.draw,memory.used,utilization.gpu --format=csv -lms 1000 -f <run>\gpu.csv`를 띄우고 항목이 끝나면 종료한다. ab_compare.py는 항목별 평균 / 최소 SM 클럭을 표에 넣고, 두 arm의 평균 클럭이 3 % 넘게 다르면 속도 판정을 보류로 표시한다. 라운드 1 앞에 버리는 soak 항목 하나를 넣어 모든 arm이 열 정상 상태에서 돌게 한다. 이 항목은 파일 캐시와 DLL도 덥힌다.
- **기대 효과**: 제품 속도는 그대로다. 측정 잡음의 가장 큰 성분(라운드 안 클럭 표류 약 9 %, 기계 상태 약 10 %, 레지스트리 1.3)을 관측 변수로 바꾼다. 0.5 s 미만 이득을 더 적은 라운드로 판정할 수 있고, new20의 80 → 75 s 불일치(6절 27번) 같은 사례를 설명할 수 있게 된다. (근거 유형: 로그에서 유도)
- **무손실 근거**: 측정 대상 프로세스 밖의 별도 프로세스가 드라이버 상태만 읽는다.
- **잃을 수 있는 것**: 1 Hz 폴링이 CPU와 드라이버 락을 조금 쓴다. 두 arm에 똑같이 걸린다. soak 항목만큼 벤치 시간이 늘어난다(라운드당 약 1-2분).
- **검증 방법**: 같은 arm을 표본기 있음 / 없음으로 4회씩 교대해 벽시계 차이가 잡음(약 2 s) 안인지 본다. gpu.csv의 평균 클럭과 항목 시간의 상관을 구해 보정이 쓸모 있는지 확인한다.
- **선행 기록**: 1.3 Thermal drift, 1.4 Thermal, 6절 26-27번. 교대 arm은 채택되어 있고 클럭 동시 기록과 soak는 없다.

#### LOS-04 · WDDM 공유 메모리 spill이 조용히 일어난다: 감지 카운터와 벤치용 '넘기지 말고 실패' 상한이 없다
- **등급**: 영향 A · 정확성 E0 · 공수 S · 우선순위 P0 · 분류 memory-vram · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/stt_models.py:191-205; src/audioanalizer/pipeline/runner.py:52-59; ops/msi/tests/opt/ab_run.py`
- **현재 동작**: `_trim_cuda_cache`는 예약 - 할당이 512 MiB를 넘을 때만 `empty_cache()`를 부르는 수동 보정이다. 주석대로 Windows에서는 예약이 카드 메모리를 넘으면 실패하지 않고 느려진다. cudaMalloc이 공유 메모리로 성공해 버리므로 PyTorch 할당기의 "실패하면 캐시 블록을 회수하고 재시도" 경로가 돌지 않는다. 레지스트리 1.4는 spill 사고를 여럿 기록한다(0.12-0.19배 속도, 20배 느린 행, 200 s 대신 600 s). 코드와 하니스에는 spill을 잡는 장치가 없고, torch의 피크 수치에는 CUDA 컨텍스트와 cuDNN / cuBLAS 작업 공간이 빠져 있다.
- **제안**: (1) 하니스: 항목마다 `typeperf "\GPU Adapter Memory(*)\Shared Usage" "\GPU Adapter Memory(*)\Dedicated Usage" -si 1 -o <run>\gpumem.csv`를 돌린다. NVIDIA 어댑터의 Shared Usage가 기준선보다 약 64 MB 넘게 오르면 ab_compare가 그 항목의 시간을 무효로 표시한다. (2) 벤치 전용 상한: 환경 변수(예: `AUDIOANALIZER_CUDA_CAP_MB`)가 있으면 첫 CUDA 사용 직후 `torch.cuda.set_per_process_memory_fraction(cap/total)`을 호출한다. 그러면 초과 시 할당기가 캐시를 회수하고 그래도 모자라면 OutOfMemoryError를 낸다. 기본은 미설정으로 지금과 같다. (3) 운영 선택지: NVIDIA 제어판의 프로그램별 "CUDA - Sysmem Fallback Policy = Prefer No Sysmem Fallback". 같은 효과이지만 기본 인터프리터 전체에 걸린다. `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb`의 단편화 효과도 같은 카운터로 잴 수 있다.
- **기대 효과**: 정상 실행의 속도는 그대로다. spill된 실행(5-8배 느림)을 즉시 드러낸다. 상한을 켜면 캐시 회수가 자동으로 돌아 일부 spill을 피할 수 있다. 헤드룸은 피크 4836 MB 대 전용 최대 5994 MB에서 torch 밖 사용분을 뺀 값인데 그 크기는 측정 필요다. (근거 유형: 로그에서 유도)
- **무손실 근거**: 할당기가 어느 블록을 언제 돌려주는지만 바뀌고 텐서 값과 연산 순서는 같다. 단 OOM이 나면 그 단계는 실패한다.
- **잃을 수 있는 것**: 상한을 제품 기본값으로 켜면 느리게라도 끝났을 실행이 STAGE_FAILED로 떨어진다. 이는 출력 손실이므로 기본은 꺼 두어야 한다. 할당기의 자동 회수는 임의 시점의 empty_cache와 같아 R99의 CUDA graph 수명 문제(illegal memory access, 복구 불가)를 다시 건드릴 수 있다. opt-gfree-toy를 상한을 켠 채 다시 돌려 확인해야 한다. 제어판 설정은 사용자 기기 설정이다.
- **검증 방법**: quick suite를 상한 없음 / 상한 5200 MB로 교대해 출력 그룹 0 차이와 시간 차이를 본다. 일부러 batch를 키운 실행에서 Shared Usage 카운터가 오르고 상한 arm은 OOM으로 끝나는지 확인한다. opt-gfree-toy를 상한을 켠 채 재실행한다.
- **선행 기록**: 1.4 WDDM shared-memory spill, R99, R102, R105. 스택 주석(stt_models.py:191-194)은 원인을 알고 있다. 감지 카운터와 할당기 상한은 레지스트리에 없다.

#### LOS-05 · analyze_on_msi.ps1이 실행마다 연결 7-8개를 열고 코드 전체를 다시 동기화한다
- **등급**: 영향 A · 정확성 E0 · 공수 M · 우선순위 P0 · 분류 io · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `scripts/second_pc/analyze_on_msi.ps1:33-44; scripts/second_pc/analyze_on_msi.ps1:47-83; scripts/second_pc/analyze_on_msi.ps1:87-109`
- **현재 동작**: 실행 한 번에 ssh 3회(47행 mkdir, 59행 untar / pip 확인, 87행 analyze)와 scp 4-5회(56행 code.tgz, 77행 입력, 81행 config, 101행 결과, 107행 mp3)를 연다. Windows OpenSSH는 연결을 재사용하지 못하므로 매번 핸드셰이크를 하고 MSI에서 powershell.exe를 새로 띄운다. `-NoSync`가 없으면 src, scripts, configs, data, schema, tests 등 전체를 tar로 묶어 보내고 푼다(52-63행). 변경 여부는 보지 않는다.
- **제안**: (1) 동기화 대상의 (상대 경로, 길이, LastWriteTimeUtc) 목록의 SHA-256을 구해 지난 성공 동기화의 값(로컬 스탬프 파일, 원격 `.sync.sha256`)과 같으면 tar / scp / untar를 건너뛴다. analyze 단계가 원격 스탬프를 먼저 확인하고 다르면 전용 종료 코드로 돌아와 전체 동기화 후 다시 실행한다. (2) 업로드를 scp 한 번(`scp a b c host:run/`)으로, 다운로드도 한 번으로 묶는다. (3) untar / pip 확인과 analyze를 한 ssh 스크립트에 넣는다. 연결은 7-8개에서 4개로 줄고, 코드가 바뀌지 않은 실행에서는 tar 왕복이 없어진다.
- **기대 효과**: 연결 3-4개가 줄어든다. 연결 하나에 SSH 핸드셰이크와 원격 PowerShell 시작으로 0.3-1 s가 든다고 보면 사용자가 체감하는 종단 시간에서 1-4 s다(추정, 측정 필요). 코드가 바뀌지 않은 실행의 tar 왕복 시간도 더해진다. 분석 자체의 시간과 quick suite 수치에는 영향이 없다. (근거 유형: 정적 추정)
- **무손실 근거**: 같은 파일이 같은 위치에 놓이고 같은 명령이 실행된다. 전송의 묶음과 생략만 바뀐다.
- **잃을 수 있는 것**: 스탬프가 어긋나면 낡은 코드로 분석할 수 있다. 레지스트리 1.4에 "Stale code on the MSI" 사고가 있다. 그래서 원격 스탬프 검증과 불일치 시 전체 동기화가 반드시 필요하다. 단계가 합쳐지면 오류 메시지의 단계 구분이 거칠어진다.
- **검증 방법**: 각 단계를 Measure-Command로 감싸 전후를 비교한다. 파일 하나를 고친 뒤 실행해 재동기화가 일어나는지, 원격 트리의 파일 해시가 로컬과 같은지 확인한다. 결과 JSON은 바이트 단위로 같아야 한다.
- **선행 기록**: 없음(1.4의 'Stale code on the MSI'는 위험 근거).

#### LOS-06 · prosody 자식에게 오디오를 파이프로 복사한다: 긴 파일에서 오디오만큼의 RAM이 한 벌 더 든다
- **등급**: 영향 A · 정확성 E0 · 공수 M · 우선순위 P0 · 분류 memory-ram · 분석가 신뢰도 low · **검증 미완**
- **위치**: `src/audioanalizer/_child_stage.py:50-74; src/audioanalizer/_child_stage.py:133-135; src/audioanalizer/pipeline/stages/prosody.py:147`
- **현재 동작**: 부모는 `np.ascontiguousarray(ctx.audio)`의 원시 바이트를 익명 파이프에 쓰고(74행) 자식은 `_read`가 `bytearray(n)`에 받는다(133-135행, main()은 읽지 않았다). 오디오는 두 프로세스에 한 벌씩 있다. 16 kHz mono 기준 5분에 19 MB(float32), 100분에 384 MB(float32) 또는 768 MB(float64)다. 자식은 이어서 float64 사본을 만든다(prosody.py:147). 레지스트리 1.4는 보고되는 피크 RAM이 두 프로세스 피크의 합이라고 적는다.
- **제안**: ingest가 mono 배열을 `multiprocessing.shared_memory.SharedMemory`(Windows의 페이지 파일 기반 이름 있는 매핑) 위에 두고 `ctx.audio`를 그 버퍼의 ndarray로 만든다. 자식에게는 헤더에 매핑 이름, dtype, shape만 보낸다. 자식은 읽기 전용으로 매핑해 같은 물리 페이지를 쓴다. 매핑을 열지 못하면 지금의 파이프 경로로 간다. SharedMemory 객체는 Context가 실행 끝까지 들고 있다가 닫는다.
- **기대 효과**: 실제 물리 RAM이 오디오 한 벌만큼 준다: 5분에 19 MB, 100분에 384 MB(float32 가정). 파이프 전송(100분에 수백 ms, 작성 스레드)도 없어진다. 단 하니스가 프로세스별 working set을 더하면 공유 페이지가 양쪽에 다 잡혀 수치는 줄지 않을 수 있다. private bytes로 재야 한다. (근거 유형: 정적 추정)
- **무손실 근거**: 자식이 보는 표본 바이트가 같다. 전달 수단만 바뀐다.
- **잃을 수 있는 것**: 매핑 수명 관리가 필요하다. 뷰가 남은 채 닫으면 BufferError가 난다. ctx.audio가 읽기 전용 매핑이 되면 제자리 수정 코드가 있을 경우 깨진다(전수 확인 필요). ingest 시점에 사본이 잠깐 한 벌 더 생기지만 그때는 RAM이 낮은 구간이다. 짧은 파일에서는 이득이 없다.
- **검증 방법**: tests/test_child_stage.py에 공유 메모리 경로와 파이프 경로의 결과가 같다는 테스트(writes, info, warnings 전부)를 추가한다. 60분 합성 입력으로 자식의 private bytes 피크를 전후 비교한다. 매핑 실패를 주입해 fallback을 확인한다.
- **선행 기록**: R34(자식 프로세스 채택), 1.4(피크 RAM은 두 피크의 합). 전달 수단은 다뤄지지 않았다.

#### LOS-02 · CPU 전용 모드에서 silero import의 set_num_threads(1)이 모든 모델 단계를 1스레드로 묶는다
- **등급**: 영향 S · 정확성 E3 · 공수 S · 우선순위 P1 · 분류 config-ops · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/vad.py:95-101; src/audioanalizer/pipeline/stages/vad.py:153; src/audioanalizer/pipeline/runner.py:37-49`
- **현재 동작**: `silero_vad` import가 `torch.set_num_threads(1)`을 프로세스 전체에 남긴다(레지스트리 1.4: "Silero's set_num_threads(1) holds for new threads", 6절 20번). src에는 set_num_threads / get_num_threads 호출이 없다(grep 0건). VAD는 두 번째 단계이므로 `_resolve_device`가 "cpu"를 돌려주는 실행에서는 pyannote, ECAPA, Whisper, Granite, Qwen3, aligner, DiCoW, AST, laya가 모두 intra-op 1스레드로 추론한다. 이 상태는 설계가 아니라 import의 부작용이며, CPU 전용 모드는 캠페인의 어떤 arm에서도 측정되지 않았다.
- **제안**: 설정 키(예: `cpu.torch_threads`, 기본 None = 지금과 같음)를 둔다. device가 "cpu"이고 값이 N이면 VAD 단계가 끝난 뒤 러너가 `torch.set_num_threads(N)`을 호출한다. Silero를 다시 부르는 구간(VAD 2차 패스)은 `set_num_threads(1)`로 감싸 Silero의 값을 지킨다(R51: 4스레드에서 확률 1,926개가 달라짐). GPU 모드에서는 건드리지 않는다. 그 뒤의 CPU torch 연산이 fbank 0.36-0.39 s 수준이고, 동시 스레드가 있는 상태에서 전역 스레드 수를 바꾸면 경합이 생기기 때문이다. 기본값을 바꾸는 것은 CPU 모드 A/B가 통과한 뒤에만 한다.
- **기대 효과**: 측정 필요. GEMM / convolution이 지배하는 모델 추론은 물리 코어 6개에서 1스레드보다 몇 배 빠를 것으로 본다. MSI에서 `device: cpu`로 quick suite의 한 항목(예: fleurs_en_us)을 N=1과 N=6으로 재면 된다. (근거 유형: 측정 필요)
- **무손실 근거**: E3다. 스레드 수가 바뀌면 MKL GEMM / convolution의 분할과 합산 순서가 달라져 logit 마지막 비트가 바뀔 수 있고 argmax(토큰), 임계값, 클러스터 결정이 뒤집힐 수 있다. 기본값은 유지하고 CPU 모드 A/B 규칙으로 동등 이상이 증명될 때만 채택할 수 있다.
- **잃을 수 있는 것**: 출력 변화가 있다(E3, 위와 같음). 전역 설정이라 스레드 경합이 있으므로 단계 경계에서만 바꿔야 한다. 다른 프로세스와 코어를 다투면 느려질 수 있다. 옵션이 꺼진 기본 상태에서는 잃는 것이 없다.
- **검증 방법**: CPU 모드에서 N=1 대 N=6을 quick suite 전체로 A/B한다(WER / CER / cpWER / DER과 출력 그룹 비교). 테스트 하나는 옵션이 꺼졌을 때 VAD 뒤의 `torch.get_num_threads()`가 1인지, 다른 하나는 옵션이 켜져도 Silero 확률이 비트 단위로 같은지 본다.
- **선행 기록**: R51(Silero 자체의 2 / 4스레드: 기각), 6절 20번(import가 남긴 1스레드: 미해결). 차이점: Silero가 아니라 그 뒤 단계의 CPU 전용 모드를 다루고, GPU 모드는 제외한다.

#### LOS-08 · Defender 실시간 검사가 import / 프로세스 시작 / 임시 mp3에 주는 비용이 측정된 적이 없다
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 import-startup · 분석가 신뢰도 low · **검증 미완**
- **위치**: `scripts/second_pc/analyze_on_msi.ps1:93; src/audioanalizer/pipeline/stages/ingest.py:51-55`
- **현재 동작**: 새 프로세스는 매번 수천 개의 .pyc와 대형 DLL(torch, cuDNN)을 열고, 영상 입력이면 %TEMP%에 새 mp3를 만든 뒤 곧바로 다시 연다(ingest.py:51-55). 열기와 stat은 모두 Defender 필터를 지난다. 레지스트리는 import self time 6.45 s, 프로세스 시작과 종료 1.3 s[R11], pyannote load의 realpath 0.38 s[R29]를 적지만 그 가운데 검사 시간이 얼마인지는 재지 않았다.
- **제안**: 설정을 바꾸지 않고 먼저 잰다. 관리자 PowerShell에서 `New-MpPerformanceRecording -RecordTo mp.etl`을 켠 채 `cli_wall.ps1`로 회의를 한 번 돌리고, `Get-MpPerformanceReport -Path mp.etl -TopProcesses 5 -TopFiles 20 -TopScansPerFile 3`으로 python.exe 몫의 검사 시간을 본다. 0.5 s를 넘으면 사용자에게 선택지를 준다. (a) `D:\aa-models`만 제외한다(가중치 데이터). (b) venv와 모델을 Dev Drive로 옮긴다(performance mode는 비동기 검사라 보호가 유지된다). (c) venv 제외는 실행 코드이므로 권하지 않는다.
- **기대 효과**: 측정 필요. 상한은 위 세 수치의 합(약 8 s)의 일부다. 검사 몫이 작게 나오면 이 항목은 닫는다. (근거 유형: 측정 필요)
- **무손실 근거**: 파일 내용과 연산은 같다. 파일을 여는 지연만 달라진다.
- **잃을 수 있는 것**: 제외 설정은 보안 수준을 낮춘다. pyannote 체크포인트와 Silero의 jit는 pickle 계열이라 모델 폴더도 순수 데이터가 아니다. 관리자 권한이 필요하고 사용자 기기 설정이다(R40과 같은 성격). 측정만 할 때는 잃는 것이 없다.
- **검증 방법**: MpPerformanceReport의 총 검사 시간으로 판정한다. 선택지를 적용하면 `cli_wall.ps1`을 교대로 10회 이상 돌리고 `-X importtime` 합계로 확인한다. 출력 JSON은 같아야 한다.
- **선행 기록**: 6절 14번(import 비용의 정확한 절감 미검토), R11, R29. 검사 비용 측정은 없다.

#### LOS-09 · CUDA 동기화 대기가 기본 spin 정책이면 STT 내내 코어 하나가 헛돌며 열을 보탠다(실험 항목)
- **등급**: 영향 B · 정확성 E0 · 공수 S · 우선순위 P1 · 분류 gpu-inference · 분석가 신뢰도 low · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/runner.py:37-49`
- **현재 동작**: 코드에 CUDA 대기 정책 설정이 없다(grep 0건). CUDA의 기본 정책(auto)은 컨텍스트 수가 논리 CPU 수(12) 이하이면 결과를 기다리는 호스트 스레드를 양보 없이 돌린다. GPU busy 비율이 Whisper 76 %, detection 82 %, Granite 92 %이므로 STT 53 s의 대부분에서 메인 스레드가 코어 하나를 채울 것으로 본다(실측 필요). 이 노트북은 카드가 86-87 C에서 소프트웨어 thermal slowdown에 걸려 있어 CPU의 열이 GPU 클럭에 영향을 줄 수 있다.
- **제안**: 환경 변수(예: `AUDIOANALIZER_CUDA_SYNC=blocking|yield`, 기본 미설정 = 지금과 같음)가 있을 때만 첫 CUDA 컨텍스트 생성 전에 ctypes로 torch\lib의 cudart DLL에서 `cudaSetDeviceFlags(4 또는 2)`를 호출한다. `_resolve_device`의 `torch.cuda.is_available()` 직후가 그 자리다. 실패하면 조용히 기본 정책으로 간다. LOS-03의 클럭 로그와 함께 벽시계, 프로세스 CPU 초, 평균 SM 클럭을 A/B한다.
- **기대 효과**: 측정 필요. 효과는 두 방향이다. CPU 시간이 수십 초 줄고 열이 줄어 GPU 클럭이 오를 수 있다. 반대로 동기화마다 깨어나는 지연이 붙는다. launch에 묶인 language ID(14 ms window에 동기화 4회)에서는 수 % 느려질 수 있다. (근거 유형: 측정 필요)
- **무손실 근거**: 호스트 스레드가 GPU를 기다리는 방식만 바뀐다. 커널, 입력, 순서는 같다.
- **잃을 수 있는 것**: 어느 항목이든 느려지면 채택할 수 없다. DLL 이름이 torch 빌드에 묶인다(cu126). 문서화되지 않은 결합이라 torch를 올릴 때 깨질 수 있다. 그래서 실험용 스위치로만 두고 기본은 그대로 둔다.
- **검증 방법**: 먼저 STT 단계의 프로세스 CPU 초 대 벽시계로 spin을 확인한다. 그다음 quick suite를 기본 / blocking / yield로 교대 3-4라운드 돌린다. 출력 그룹 0 차이, 항목별 시간, 평균 SM 클럭을 본다.
- **선행 기록**: R88, R106(대기 전에 다음 단계를 큐에 넣기: 이득 없음), R94(동기화 뒤 약 1 ms GPU 유휴). 대기 정책 자체는 레지스트리에 없다.

#### LOS-07 · DiCoW가 디스크에 fp32(3.32 GiB)로 있어 load마다 두 배를 읽고 fp16으로 바꾼다
- **등급**: 영향 B · 정확성 E1 · 공수 M · 우선순위 P2 · 분류 io · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/_fastload.py:283-326`
- **현재 동작**: `_read`는 파일의 dtype 그대로 GPU에 텐서를 만들어 바이트를 채우고, 변환은 그 뒤 `.to(device, dtype)`에서 일어난다(_fastload.py:15의 설명). 레지스트리 2절에 따르면 DiCoW는 F32로 3.32 GiB이고 가중치 8억 6천만 개를 load마다 fp16으로 바꾼다. 회의에서 load는 1.10 s다. AST도 F32 0.32 GiB를 float16으로 올린다. 가중치 전체는 약 17.3 GiB다. 레지스트리에 '16 GB' 표기가 있으나 문맥은 확인하지 못했다. MSI의 RAM이 그만큼이라면 가중치 전부가 대기 캐시에 머물 수 없다.
- **제안**: 최초 1회, 지금의 load 경로 그대로 fp16으로 올린 state dict를 `models_dir` 아래 파생 safetensors(F16, 1.66 GiB)로 저장한다. 키는 원본 파일의 크기, mtime, 헤더 해시다. 이후 load는 파생 파일을 읽는다. 파생 파일이 없거나 키가 다르면 원본 경로로 간다. AST에도 같은 방식을 쓴다. 네트워크는 쓰지 않는다. 디스크는 약 1.8 GiB 더 든다.
- **기대 효과**: 읽는 양이 3.32 → 1.66 GiB로 준다. DiCoW load 1.10 s 가운데 읽기와 전송 몫이 절반쯤 줄어 회의에서 0.2-0.4 s로 추정한다(측정 필요). 페이지 캐시 점유는 1.66 GiB 줄고 load 중 fp32 텐서가 잠깐 GPU에 있는 일도 없어진다. (근거 유형: 정적 추정)
- **무손실 근거**: 파생 파일은 지금 load가 만드는 fp16 값을 그대로 저장한 것이다. 변환이 결정적이면 모든 텐서가 비트 단위로 같다. 테스트로 증명한다.
- **잃을 수 있는 것**: 원본이 바뀌었는데 파생 파일이 남으면 낡은 가중치를 쓴다(키 검증으로 막는다). 디스크가 약 1.8 GiB 더 든다. 로컬 파생 사본이므로 배포는 아니지만 LICENSES.md에 한 줄을 적어야 한다. config를 함께 두는 로컬 디렉터리 load 경로를 유지보수해야 한다.
- **검증 방법**: MSI에서 두 경로로 올린 모델의 state dict를 텐서마다 `torch.equal`로 비교한다. meet_EN2002b-5m에서 출력 그룹 0 차이, SpeakerStt load 타이머, 피크 CUDA를 A/B한다.
- **선행 기록**: R21(GPU에서 모델 전체를 한 번에 변환: 피크 CUDA 때문에 기각), R24(mmap load: 기각). 디스크의 파생 fp16 파일은 레지스트리에 없다.

### 6.14.4 채택 후보 (영향 C: 미세 최적화 · 코드 건강)

#### LOS-10 · torch intra-op 1스레드가 silero import의 부작용으로만 유지된다: 명시적 고정과 회귀 테스트가 없다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 other · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/pipeline/stages/vad.py:95-101; src/audioanalizer/_silero_batch.py:23-26; pyproject.toml:33`
- **내용**: `_load_silero`는 `from silero_vad import load_silero_vad`만 한다. 프로세스의 torch 스레드 수가 1인 것은 그 패키지가 import 때 설정하기 때문이다. `_silero_batch`의 설명도 "torch's intra-op threads stay at silero's 1 in every thread"에 기댄다. 그 뒤 CPU에서 도는 torch 연산(pyannote fbank의 mel 행렬 곱 등)의 반올림이 이 상태에 묶인다. silero-vad의 버전 상한이 없으므로 상위 버전이 그 줄을 없애면 코드 변경 없이 수치와 속도가 달라질 수 있다. → `_load_silero`에서 load 직후 `torch.set_num_threads(1)`을 명시적으로 호출한다. 지금은 아무 변화가 없는 호출이다. Silero VAD 단계 뒤 `torch.get_num_threads() == 1`을 확인하는 테스트를 추가한다. energy VAD + 모델 조합(기본 아님)은 지금의 기본 스레드 수를 그대로 둔다. 그 조합의 출력을 바꾸지 않기 위해서다.
- **효과와 무손실 근거**: 속도 이득은 없다. 의존성을 올릴 때 출력이 조용히 바뀌는 경로 하나를 막는다(결정성). (정적 추정) / 이미 1인 값을 다시 1로 설정한다. 어떤 연산도 달라지지 않는다.

#### LOS-11 · 긴 무인 실행 중 Windows 절전을 막는 요청이 없다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 other · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/cli.py:56-68; scripts/second_pc/enable_ssh_server.ps1:65-66`
- **내용**: CLI는 실행 상태 요청을 하지 않는다(src의 ctypes / windll 사용은 winmf.py뿐이다). enable_ssh_server.ps1은 `powercfg /change standby-timeout-ac 0`을 선택 사항 주석으로만 남긴다. 100분 파일의 분석은 수십 분이 걸리고 ssh나 무인 실행에는 사용자 입력이 없다. 전원 설정에 따라 실행 중 절전에 들어갈 수 있다. 실제로 들어가는지는 기기 설정에 달려 있어 확인이 필요하다. → analyze 명령의 시작에서 win32일 때 `ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)`(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)을 호출하고 finally에서 `0x80000000`으로 푼다. 다른 OS에서는 아무것도 하지 않는다. 화면 꺼짐은 막지 않는다. 호출 자체는 try로 감싼다.
- **효과와 무손실 근거**: 정상 실행의 시간은 그대로다. 절전으로 실행이 멈추거나 깨어난 뒤 CUDA 오류로 죽는 경우를 없앤다. 그 경우의 손실은 실행 전체다. (정적 추정) / OS 전원 요청 하나뿐이며 파이프라인 연산과는 무관하다.

#### LOS-14 · 결과 JSON을 제자리에 한 번에 쓴다: 중단되거나 동기화 프로그램이 읽으면 잘린 파일이 남는다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 correctness-bug · 분석가 신뢰도 high · **검증 미완**
- **위치**: `src/audioanalizer/cli.py:56-64`
- **내용**: `output.write_text(text, encoding="utf-8")`가 대상 경로에 직접 쓴다(59행). 쓰는 도중 프로세스가 죽으면 잘린 JSON이 남는다. OneDrive 같은 동기화 프로그램이나 래퍼의 scp(analyze_on_msi.ps1:101)는 쓰는 중인 파일을 볼 수 있다. OSError일 때의 fallback(60-63행)은 있다. → 같은 폴더의 임시 이름(`output.name + ".tmp"`)에 쓴 뒤 `os.replace(tmp, output)`로 바꾼다. replace가 OSError를 내면 지금의 fallback 경로로 간다. 바이트 내용은 같다.
- **효과와 무손실 근거**: 속도 변화는 없다(rename 한 번). 부분 파일이 보이는 경우를 없앤다. (정적 추정) / 같은 문자열을 같은 인코딩으로 쓴다. 파일이 나타나는 방식만 원자적으로 바뀐다.

#### LOS-15 · 노트북의 저장소가 OneDrive 안에 있어 __pycache__와 묶음 파일이 동기화 대상이 된다
- **등급**: 영향 C · 정확성 E0 · 공수 XS · 우선순위 P2 · 분류 dev-loop · 분석가 신뢰도 low · **검증 미완**
- **위치**: `scripts/second_pc/analyze_on_msi.ps1:51-57`
- **내용**: 저장소 경로가 `...\OneDrive\Documents\Projects\AudioAnalizer`다. 노트북에서 돌리는 테스트의 `__pycache__`와 캐시 폴더가 OneDrive 안에 쓰인다. 작업 트리 루트에 `code_new.tgz`와 `_push_new.ps1`이 미추적 상태로 있다(시작 시점의 상태 정보). analyze_on_msi.ps1 자체는 tgz를 `$env:TEMP`에 만든다(51행). 임시 mp3도 %TEMP%로 간다(ingest.py:51). 제품 경로는 OneDrive를 쓰지 않는다. → 노트북의 사용자 환경 변수에 `PYTHONPYCACHEPREFIX=%LOCALAPPDATA%\aa-pycache`를 두어 .pyc를 OneDrive 밖으로 뺀다. 코드 묶음을 만드는 보조 스크립트는 analyze_on_msi.ps1:51처럼 `$env:TEMP`에 쓰게 한다. MSI 쪽(`D:\AudioAnalizer`)은 바꿀 것이 없다.
- **효과와 무손실 근거**: 측정 필요. 노트북 개발 루프에만 해당한다. 동기화 업로드와, 동기화 프로그램이 파일을 잡고 있는 동안의 쓰기 지연이 줄어든다. 파이프라인 수치에는 영향이 없다. (측정 필요) / 바이트코드 캐시의 위치만 바뀐다. 같은 소스에서 같은 코드가 실행된다.

#### LOS-13 · 자식 프로세스와 CLI 진입이 venv 재지정기 / exe 스텁을 한 단계씩 더 거친다
- **등급**: 영향 C · 정확성 E0 · 공수 S · 우선순위 P2 · 분류 import-startup · 분석가 신뢰도 medium · **검증 미완**
- **위치**: `src/audioanalizer/_child_stage.py:59-61; scripts/second_pc/analyze_on_msi.ps1:93; pyproject.toml:75-76`
- **내용**: 자식은 `sys.executable`로 뜬다(60행). venv의 python.exe는 기본 인터프리터를 다시 자식으로 띄우는 4.4 MB 런처다(레지스트리 1.4, j17b#18). prosody 자식 하나에 프로세스가 둘 생기고, 하니스는 피크 RAM을 잴 때 그 사슬을 따라가야 한다. 래퍼는 `audioanalizer.exe` 스텁을 부른다. 스텁이 venv python.exe를, 그것이 다시 기본 python.exe를 띄운다. → 자식: `sys._base_executable`이 있고 `sys.executable`과 다르면 그것으로 띄우고 환경에 `__PYVENV_LAUNCHER__ = sys.executable`을 넣는다. 표준 라이브러리 multiprocessing의 Windows spawn이 venv에서 쓰는 방식이다. 속성이 없으면 지금대로 한다. 래퍼: `.venv\Scripts\python.exe -m audioanalizer.cli analyze ...`로 스텁 한 단계를 뺀다(cli.py:124-125에 `__main__` 진입이 있다).
- **효과와 무손실 근거**: 프로세스 생성 한 단계마다 10-50 ms로 추정한다(측정 필요). 자식 쪽은 임계 경로 밖이고 CLI 쪽은 벽시계에 그대로 든다. 피크 RAM 계측이 단순해지는 것이 부수 이득이다. (정적 추정) / 같은 인터프리터가 같은 sys.path로 같은 코드를 실행한다. 중간 런처만 빠진다.

#### LOS-12 · 드라이버 / OS 토글(전원 관리 모드, HAGS, 할당기 설정)의 영향이 한 번도 A/B되지 않았다
- **등급**: 영향 C · 정확성 E0 · 공수 M · 우선순위 P3 · 분류 config-ops · 분석가 신뢰도 low · **검증 미완**
- **위치**: `ops/msi/tests/opt/cli_wall.ps1; src/audioanalizer/config.py:559-582`
- **내용**: `apply_env`는 HF / pyannote 캐시와 오프라인 변수만 정한다. GPU 런타임 변수는 건드리지 않는다. MSI의 NVIDIA 프로그램별 설정과 Windows의 하드웨어 가속 GPU 스케줄링 상태는 기록된 적이 없다. launch에 묶인 구간이 있다: language ID는 14 ms window에 커널 launch 316회[R63, R65]이고, Whisper beam step은 가중치 읽기 하한 6 ms 대비 17 ms다[R94]. → 하니스에 환경 기록 한 줄을 추가한다: 드라이버 버전, HAGS 레지스트리 값, 전원 구성표, AC 여부. 그 위에서 토글을 하나씩 바꿔 회의와 fleurs_ja를 교대 4라운드 돌린다. 대상은 (a) NVIDIA 프로그램별 "전원 관리 모드 = 최대 성능 선호", (b) HAGS 켬 / 끔(재부팅 필요), (c) `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:<n>`이다. 채택은 모든 항목이 느려지지 않고 피크 CUDA가 늘지 않을 때만 하며, (a)와 (b)는 사용자의 결정이다.
- **효과와 무손실 근거**: 측정 필요. 방향조차 미리 말할 수 없다. 최대 성능 모드는 burst 사이의 클럭 하강을 막지만 열을 더 내 throttle을 앞당길 수 있다. (측정 필요) / 스케줄링, 전원 상태, 할당기 블록 분할만 바뀐다. 커널과 입력은 같다.

## 7. 실행 로드맵

순서의 원칙은 세 가지다. (1) 재지 못하면 채택도 못 하므로 측정 수단이 먼저다. (2) 무손실이 구성상 보장되고 공수가 작은 것부터 한다. (3) 한 arm에 한 가지만 넣고, 이득이 편차 안이면 되돌린다(8장).

### 7.1 단계

**단계 0: 측정 기반 (코드 동작 변화 없음)**

- 하니스에 긴 파일(30 / 60 / 100분), model-free, CPU 전용, cold start, 한 프로세스 다중 파일, 비영어 긴 파일, 동영상 입력 항목을 추가한다(8.3절). 이것이 없으면 W1-W4, W9-W12의 이득과 회귀를 판정할 수 없다.
- 스테이지 내부 타이머를 표준 목록으로 고정하고, STT는 chunk별 시간을 남긴다(로그 실마리 24번).
- 하니스의 신뢰도: GPU 클럭·온도 기록(LOS-03), 공유 메모리 spill 감지(LOS-04), 재시작 시 wall 기록 오류(DEV-03), 프로세스 시작 기준 wall(DEV-05), arm 교대 실행(DEV-13). 모두 검증 미완이므로 사실 확인부터 한다.
- full suite A/B를 끝낸다: 기준선 `opt-base-full`은 2026-11-17 23:51에 끝났고, new20 쪽 `opt-new20-full`과 `opt-cmp-full-n20`은 2026-11-18 02:19에 큐에 들어갔다(`journey.md`의 2026-11-18 부분). 이 결과가 new20 자체의 합격 확인이자 이후 모든 arm의 기준이다.

**단계 1: 구성상 무손실이고 작은 것 (E0-E1, 공수 XS-S)**

| 묶음 | 내용 | 먼저 볼 것 |
|---|---|---|
| W4 | `child_worth`가 STT에 일이 있는지 보게 함, child의 답을 도착 즉시 읽어 child를 바로 종료 | model-free 항목, peak RAM(자식 포함) |
| W5 | 전방에서 자동 GC 정지(gen2만 끄는 변형 LME-07을 기본 arm으로), 종료 teardown 축소 | 새 프로세스 CLI 벽시계, GC 시간 직접 계수 |
| W6 일부 | `_fastload` pinned buffer 16 → 4 MiB(SML-05), 언어 ID·pyannote 조기 해제(LGP-02) | 6항목 전부의 peak RAM / CUDA, load 시간 |
| W7 | 정렬기 지연 load(STB-01), 같은 repo의 Whisper processor 재사용(LDI-10) | 비대상 언어 파일 항목 |
| W1 | align 색인(SPK-01): 색인은 지연 생성, 짧은 파일·DiCoW 경로는 기존 경로 유지 | 옛 구현 대비 동치성 테스트(동률, 맞닿은 끝점, 길이 0 구간), 60분 항목 |
| W2 | `_prolongations` 중앙값 1회 계산(TXM-01), `plan_chunks` 스캔(STB-03), `overlaps_with` sweep(EVI-04), text_metrics span 재사용(TXM-02, LXS-03) | 100분 독백·회의 항목 |
| W3 | `frame_signal`의 전체 길이 pad 제거(DSP-02), float64 사본 조기 해제(VQP-03, DSP-04), decode의 조각 리스트(MED-03), hum Welch 행 분할(DSP-01) | 100분 항목의 peak RAM, 출력 rel 1e-6 |
| W14 | simple backend의 창별 상수 캐시(DIA-06) | model-free 항목 |

**단계 2: 재고 나서 결정할 것 (공수 S-M)**

| 묶음 | 내용 | 결정 기준 |
|---|---|---|
| W8 | AST의 load·launch를 Laya preload 앞으로(EVI-02), Laya preload를 speaker_stt 시작으로(LCP-04), AST 창 가지치기(EVI-01) | EVI-02는 -1.3 ~ +0.4 s 범위라 회의·짧은 clip·긴 파일 모두에서 느려지지 않아야 한다. LCP-04는 CUDA graph capture 중 다른 스레드의 할당이 안전한지부터 확인. EVI-01은 "행 결과가 batch 동료와 무관"하다는 성질에 기대므로 동치성 테스트가 통과해야 한다 |
| W6 나머지 | Granite step cache 예산화(SML-01), Whisper cross K/V 한 벌 공유(SMW-02) | peak CUDA 감소 실측. SML-01은 조건부 SML-03의 전제 |
| W9 | decode 루프의 reader / meter / resampler 분리(MED-01), MF 블록 묶기(MED-02: MED-01보다 먼저), true peak(DSP-03) | 48 kHz stereo 긴 mp3와 mp4 항목. sosfilt / upfirdn이 GIL을 푸는지 2스레드 scaling으로 확인 |
| W12 | 다음 route 모델 파일 read-ahead(LGP-07), 화자 분리 결과 디스크 캐시(DIA-04) | cold start 항목. 캐시는 key(파일 stat + 모델 + 설정)와 무효화 규칙이 먼저 |
| W13 | idle 감지 Whisper로 catch-all chunk 선디코드(STA-03), `_score`의 cross K/V 재계산 제거(SMW-01), reorder replay 생략(SMW-12), encoding 보관 한도(STA-05) | STA-03은 "sparse 재디코드가 불가능함이 증명될 때만"이라는 가드와 공수 L. 해당 파일 비율을 먼저 잰다 |
| W14 나머지 | simple backend의 block 단위 f0·MFCC(DIA-05) | model-free 60분 항목, 옛 구현 대비 비트 동일 |

**단계 3: 구조 변경 (공수 L-XL)**

- **W10 배치 모드**: 여러 파일을 한 프로세스에서. 전제는 꼬리 모델(AST, Laya, accent ECAPA)의 run 사이 해제(LDI-02, LGP-01, LME-04), run 사이에 남는 상태의 정리(LCP-14, gc freeze / unfreeze, seed), 한 파일의 CUDA 오류가 뒤 파일로 번지지 않게 하는 격리다. 둘째 파일부터의 시간과 peak CUDA를 다중 파일 항목으로 확인한다.
- **W11 긴 파일 전방 겹침**(RUN-01): pyannote load가 끝나는 즉시 그 스레드에서 실행을 시작해 VAD·audio_quality와 겹친다. 전제는 스테이지의 실제 의존 선언(RUN-15)과 TF32 가드(실행 중인 ResNet이 TF32로 돌면 E3가 된다)다. 손익분기가 약 26분이므로 길이 임계값을 둔다.
- **W15 pyannote in-house 포팅**(DIA-01): 상한이 import 사슬 7.8 s인데 공수가 XL이고 비트 동일 증명이 필요하다. 배치 모드(W10)가 들어가면 이 이득은 둘째 파일부터 어차피 사라지므로, W10 이후에 다시 판단한다.

**단계 4: 조건부 (E3). A/B 합격 규칙을 통과할 때만**

- Granite 4행 step(SML-03 = LGP-06): 단계 1-2의 메모리 여유(LGP-02, SML-01)가 전제. 0.6-0.8 s.
- 먼저 끝난 행에 다음 prompt 채우기(SML-02): 1.6 s 이하, 공수 L.
- 같은 frame 수끼리의 언어 ID 배치(ECA-06): 100분에 13-18 s. confidence가 바뀌면 `conf >= 0.8` 같은 판정이 뒤집혀 STT 라우팅까지 달라질 수 있다.
- DiCoW encoder 입력 절단(SPK-02): 순이득 0-1.5 s, 음수일 수도 있음. 검증자는 통과 가능성을 낮게 봤다.
- CPU 전용 모드의 torch 스레드 수(LGP-03 = LOS-02): GPU 모드에는 0, CPU 전용에서는 수 배일 수 있으나 기준 측정이 전혀 없다. Silero는 4스레드에서 확률값이 달라진 기록이 있으므로 VAD 뒤에만 되돌리는 형태여야 한다.
- 나머지 조건부(VAD-06, SPK-07, DIA-09, DSP-06, VQP-05, SMW-06, MED-15, MED-16)는 아래 표와 6장에 있다.

### 7.2 기대치 정리

| 시나리오 | 무손실(E0-E1) 묶음의 기대 | 조건부(E3)가 통과하면 추가 | 확실성 |
|---|---|---|---|
| quick 5분 회의, 단일 파일, GPU | 약 1-3 s (1-4 %): W5 0.45-0.65 s + W8 0-1.3 s + 종료 1 s 미만 | Granite 4행 0.6-0.8 s, 행 채우기 1.6 s 이하, DiCoW 절단 0-1.5 s | 낮음: W8은 부호부터 측정 필요 |
| 100분 회의, GPU | 수십 초: W1 9-18 s(비영어), W11 23-41 s, W2 수 초, W9 10-25 s(48 kHz stereo mp3) | 언어 ID 배치 13-18 s | 낮음: 전부 외삽, 5분보다 긴 실측이 없음 |
| 100분 파일의 peak RAM | 수백 MB ~ 1 GB 이상: W3(사본당 768 MB), W4(0.5 GB), W6(96 MB) | - | 중간: 산술은 검증됨, 실제 peak 지점은 미측정 |
| 여러 파일 연속 | 둘째 파일부터 파일당 8.6-8.9 s (W10) | - | 중간: 구간 시간은 실측, 합산은 유도 |
| model-free | child 기동 1.0-1.75 s 제거(W4), simple 화자 분리 수 초 / 60분(W14) | - | 중간 |
| 정렬기 비대상 언어 파일 | 0.7-1.4 s (W7) | - | 중간: load 시간은 실측, 해당 파일에서의 실행은 미측정 |

prosody의 음성 품질 계산(노트북 60분에 47.9 s 중 대부분)은 무손실 후보가 메모리 쪽뿐이다. pulse walk의 벡터화(VQP-05)는 비트 동일이 불가능해 조건부이고, GPU 실행에서는 자식 프로세스 안이라 벽시계 이득도 0이다.

### 7.3 우선순위 표

아래 표는 기계적으로 붙인 우선순위 그대로다(2.4절). "검증" 열의 "통과+2차"는 2차 의견까지 받은 것, "미완"은 검증하지 못한 것이다. 상세는 6장의 해당 ID에 있다.

**P0: 영향 S·A, 정확성 E0·E1, 공수 M 이하 (47건)**

| ID | 영역 | 제목 | 영향 | 정확성 | 공수 | 검증 | 기대 효과 |
|---|---|---|---|---|---|---|---|
| LOS-01 | OS·하드웨어 | analyze_on_msi.ps1에 GPU 열 / 클럭 / 경쟁 작업 / 전원 사전 점검과 실행 후 기록이 없다 | S | E0 | S | 미완 | 점검 자체는 시간을 줄이지 않는다. throttle 상태를 실행 전에 알려 12분 대 4.9분(14분 회의, README.md:199-205)의 차이, 곧 실행당 약 7분을 피하게 한다. 경쟁 GPU 작업으로 인한 spill(0.12-0.19배 속도, 레지스트리 1.… |
| LDI-01 | 시작·로딩 | 한 프로세스에서 여러 입력을 연속 분석하는 batch 경로: 둘째 파일부터 import, CUDA 초기화, pyannote/ECAPA/Silero load를 다시 치르지 않는다 | S | E1 | M | 통과+2차 | 둘째 파일부터 front가 14.26 s에서 stage 작업 약 6-7 s(R의 7.3 s에서 pyannote load 1.4 s 제외, ingest와 audio_quality 포함)로 줄어 약 7 s, 초회 Whisper load 0.77 s와 시작/종료 1.3 s… |
| DEV-01 | 개발 루프 | tests/synth.py의 대화 합성을 프로세스 단위로 캐시한다 (호출마다 복사본 반환) | A | E0 | XS | 미완 | 정적 추정: natural 1회 0.15-0.3 s x 약 41회 생략 + two_speaker 약 0.1 s x 24회 이상 생략 = 테스트 전체에서 약 8-14 s (MSI 135 s의 6-10 %). 복사 비용은 1.9 MB memcpy x 약 67회로 무시할 … |
| DEV-03 | 개발 루프 | ab_suite 재시작 시 run_asr 항목이 이어 돌면서 wall과 peak가 나머지 세션만의 값으로 기록된다 | A | E0 | XS | 미완 | 시간 이득이 아니라 측정의 신뢰도이다. full suite (R152, 미완)에서 재시작 한 번이 항목 하나의 wall을 최대 (세션 수-1)/세션 수만큼 줄여 보이게 하는 오류를 없앤다. quick suite는 항목당 세션 1개라 창이 매우 좁다. |
| FTS-01 | 개발 루프 | accent_norms._accent_label이 record마다 sys.path.insert(0, ...)를 실행해 sys.path가 수만-수십만 항목으로 불어나고 spawn worker의 모든… | A | E0 | XS | 미완 | 측정 필요. 정적 추정: record 15만 개이면 sys.path가 15만 항목이 되고, 새 최상위 import 하나마다 15만 × stat(Windows에서 약 5-30 µs) = 0.8-4.5 s가 든다. worker 하나가 최상위 모듈을 수백 개 import하… |
| LCP-02 | 운율·음성품질 | `Prosody.child_worth` 가 STT 에 일이 있는지 보지 않는다: stt.backend none (model-free) 실행은 child 시작 비용을 임계 경로에서 그대로 낸다 | A | E0 | XS | 통과+2차 | 60 s 이상의 STT-none 실행마다 child import 1.75 s(MSI, R34) + Popen + 오디오 pipe 전송(60분 230 MB)이 critical path에서 빠진다. 지시적으로 2분 실행은 2.03 + 1.75 s에서 2.03 s로(약 4… |
| LDI-04 | 시작·로딩 | `Prosody.child_worth`가 STT backend를 보지 않아 model-free(stt none) 실행에서 child 기동이 순수한 추가 비용이 된다 | A | E0 | XS | 통과+2차 | stt none에서는 child 시작부터 prosody 자리까지 겹칠 일이 없어(stt.py:512-516 즉시 반환, STT segment가 없으면 align도 즉시 끝남) child 기동 1.0-1.75 s와 pipe 전송(60분 16 kHz면 약 230 MB)이… |
| LME-05 | 시작·로딩 | _fastload의 pinned 버퍼를 16 MiB에서 4 MiB로 줄여 상주 pinned RAM을 128 MB에서 32 MB로 낮춘다 | A | E0 | XS | 통과+2차 | pinned 8개 x 16 MiB = 128 MB가 8 x 4 MiB = 32 MB가 되어 CUDA load가 있는 항목의 peak RAM이 최대 96 MB 준다(회의와 mix_de의 약 1.8 %, FLEURS 항목의 3.6-4.2 %). 속도는 opt-fl2에서 … |
| SML-05 | STT 모델 | _fastload.CHUNK_BYTES 16 MiB -> 4 MiB (pinned 메모리 128 -> 32 MiB, 속도는 opt-fl2에서 noise 수준) | A | E0 | XS | 통과+2차 | pinned buffer 128 -> 32 MiB로 첫 GPU load 이후 RSS가 96 MiB 줄어드는 것은 확실하다. peak RAM 반영은 항목마다 다르다: R16에서 buffer를 넣었을 때 mix_de는 +127 MB, meeting은 +8 MB였으므로 m… |
| STB-01 | STT 라우팅 | 정렬기가 다루지 않는 언어만 남은 파일에서도 forced aligner를 load하고 release한다 (지연 load로 제거) | A | E0 | XS | 통과+2차 | Qwen3-ASR의 정렬기 비대상 언어(nl, ar, pl, tr 등 19개)만 남은 파일에서 load 1.38 s(R122)가 사라진다. release의 gc와 empty_cache를 그대로 두면 1.4 s, 함께 건너뛰면 약 1.5 s이고, cold run과 CP… |
| TXM-01 | 텍스트 | `_prolongations`가 단어마다 같은 길이 그룹의 중앙값을 다시 정렬해 구한다 (화자 단어 수에 2차) | A | E0 | XS | 통과+2차 | 정렬 비용 약 13 ns x G log2 G는 CPython의 float 정렬 실측 규모와 맞는다. 영어 독백 15,000단어(100분)에서 N² x Σp²(0.13) x log2 G(약 11) x 13 ns ≈ 4 s, 4인 60분 회의는 합계 약 0.4 s, qu… |
| DEV-02 | 개발 루프 | MSI 테스트 게이트에 pytest-xdist (MIT) 를 `--dist loadfile`로 도입한다 | A | E0 | S | 미완 | 측정 필요. 하한은 가장 큰 그룹 (CUDA 묶음: test_stt 122 + test_stt_router 78 + test_speaker_stt 22개 함수)의 단독 시간이다. `--durations`로 파일별 합을 먼저 재야 한다. worker마다 torch im… |
| DEV-04 | 개발 루프 | load_esb / load_voxpopuli가 표본 50개를 위해 parquet 파일의 audio 열 전체를 읽는다 | A | E0 | S | 미완 | peak가 shard 크기에서 row group 하나 크기로 줄어든다. 절대값은 측정 필요 (shard 수백 MB 추정; 1380 MB 차이 중 몇 MB가 여기서 오는지 미확인). 무작위 pick은 대부분의 group에 닿으므로 I/O 시간 이득은 기대하지 않는다. |
| DEV-05 | 개발 루프 | ab_run이 프로세스 시작 기준 wall을 함께 기록하고 torch 선행 import 없이도 돌 수 있게 한다 | A | E0 | S | 미완 | import / 시작 단계를 건드리는 변경마다 별도 cli_wall 확인 (약 690 s)이 quick suite 한 번으로 대체되고, 6개 항목 모두에서 fresh-process wall이 나온다. 정적 산술이다. |
| FTS-03 | 개발 루프 | gradient checkpointing이 encoder와 decoder 64층 전부에 고정이다: 메모리가 큰 cloud GPU용 `--grad-ckpt {all,encoder,none}` 선택 | A | E1 | S | 미완 | 측정 필요. 정적 추정: `none`은 step의 최대 약 25 %(4F -> 3F), `encoder`는 decoder forward 몫인 약 3-4 %이다. `none`은 sample당 encoder activation이 수 GB라서 batch 16이면 80 GB… |
| LGP-02 | 화자 분리 | pyannote와 LID ECAPA가 쓸모가 끝난 뒤에도 Granite 피크 구간에 상주한다 (reserved 134 MB 이내) | A | E0 | S | 통과+2차 | 시간 이득은 0이고 메모리만이다. 두 모델의 fp32 크기를 파라미터 수로 추정하면 ECAPA 약 85 MB + pyannote 약 33 MB = 약 118 MB이며, peak CUDA 감소는 최대 그만큼(4836 MB의 약 2.4 %)이다. 등록부에서 '134 MB… |
| DSP-01 | dsp·음질 | hum_frequency_hz의 64000점 Welch가 131 MB 배열 여러 개를 만들고 32001 bin 전부를 후처리한다 (읽는 것은 35-75 Hz의 161 bin) | A | E1 | S | 통과+2차 | 임시 메모리는 fr + fr*window + spec이 겹치는 393 MB(임시 재사용이 없으면 458 MB)이고, bin 제한만으로는 이 세 배열이 그대로라 메모리는 행 분할(m = 32: 약 49 MB)이 있어야 준다. 시간은 FFT 뒤 65 MB짜리 pass 5… |
| DSP-02 | dsp·음질 | frame_signal의 np.pad가 level/f0 track 호출마다 전체 파일 float64 사본을 만든다 (audio_quality 2회, prosody 5회) | A | E1 | S | 통과+2차 | 호출마다 8n byte 임시가 사라진다(5분 38 MB, 60분 461 MB, 100분 768 MB): prosody child의 peak는 hum이 없을 때 28n -> 20n byte로 바로 내려가고(quick meeting은 5289 MB 중 -38 MB, 40… |
| LME-06 | 언어 ID | 단발 CLI 실행에서 언어 ID 분류기를 STT 시작 전에 내려 피크 CUDA의 프런트 잔류분을 줄인다 | A | E0 | S | 통과+2차 | 상한 134 MB는 pyannote 몫(lru_cache로 유지된다)을 포함한 reserved 값이라 과하다. ECAPA 몫 약 85 MB(가중치 약 2,100만 개 x 4 byte, 직접 확인은 못 했다)가 meeting과 mix_de의 allocated peak에… |
| MED-03 | 미디어·VAD | decode()가 16 kHz 조각 리스트와 np.concatenate 결과를 동시에 들고 있어 peak가 2배 | A | E0 | S | 통과+2차 | decode의 일시 peak가 16 kHz 신호 한 벌만큼 준다(100분 mono 768 -> 384 MB, stereo 1,536 -> 768 MB). memcpy와 page fault 한 벌이 없어져 100분 stereo에서 0.2-0.5 s로 추정한다(미측정).… |
| LOS-03 | OS·하드웨어 | 벤치 하니스가 GPU 클럭 / 온도를 기록하지 않아 열 표류(약 9 %)가 1 % 미만 판정을 덮는다 | A | E0 | S | 미완 | 제품 속도는 그대로다. 측정 잡음의 가장 큰 성분(라운드 안 클럭 표류 약 9 %, 기계 상태 약 10 %, 레지스트리 1.3)을 관측 변수로 바꾼다. 0.5 s 미만 이득을 더 적은 라운드로 판정할 수 있고, new20의 80 → 75 s 불일치(6절 27번) 같은… |
| LOS-04 | OS·하드웨어 | WDDM 공유 메모리 spill이 조용히 일어난다: 감지 카운터와 벤치용 '넘기지 말고 실패' 상한이 없다 | A | E0 | S | 미완 | 정상 실행의 속도는 그대로다. spill된 실행(5-8배 느림)을 즉시 드러낸다. 상한을 켜면 캐시 회수가 자동으로 돌아 일부 spill을 피할 수 있다. 헤드룸은 피크 4836 MB 대 전용 최대 5994 MB에서 torch 밖 사용분을 뺀 값인데 그 크기는 측정 … |
| RUN-02 | 오케스트레이션 | 전방(CLI import부터 STT 시작 전까지)에서 자동 GC를 멈추고 기존 freeze 지점에서 collect + freeze + 재개한다 | A | E0 | S | 통과+2차 | registry 3.8절의 plain run 으로 다시 계산하면 STT 전 자동 수집은 전 세대 합 0.66-0.67 s 다(meeting 2.065 − 1.404, mix_de 1.719 − 1.062). freeze 의 collect 1회(0.15-0.18 s)는… |
| RUN-03 | 오케스트레이션 | 자식 프로세스의 답을 도착 즉시 읽어 자식이 prosody 계산 직후 종료하게 한다 (지금은 STT 내내 메모리를 쥔 채 write에서 막혀 있다) | A | E0 | S | 통과+2차 | R34 의 +321 / +284 MB 는 지표 정의상 main peak + child peak 의 합이라(prior_art.md:42) child 수명과 무관하고 이 변경으로 줄지 않는다(main 이 답 bytes 약 0.5 MB 를 더 쥘 뿐이다). 실제 동시 pe… |
| VQP-02 | 운율·음성품질 | child의 답이 4 KB pipe에 막혀 child 프로세스가 STT 내내 살아 있다: reader 스레드로 답을 미리 받아 child를 곧바로 종료시킨다 | A | E0 | S | 통과+2차 | child가 STT 시작 + 약 3.6 s에 끝나므로 그 뒤 약 58 s 동안 import 108 MB + float32 오디오(5분 19 MB, 100분 384 MB)가 빠진다: 5분 약 130 MB, 100분 약 0.5 GB다. 다만 R34의 true peak 증… |
| VQP-03 | 운율·음성품질 | 전체 파일 float64 배열 3개(x, x_lvl, x_f0)가 f0_track 동안 동시에 살아 있다: 호출 순서를 바꾸고 일찍 놓는다 | A | E0 | S | 통과+2차 | hum이 있으면 stage peak가 24N에서 16N으로 8N 바이트 준다(5분 38 MB, 60분 461 MB, 100분 768 MB: 산술이 맞고 TARGET_SR = 16000이다). hum이 없는 보통 파일은 dc_block과 intensity 구간에 x와 … |
| SPK-01 | DiCoW·align | align 규칙 1의 `_overlap_by_speaker` 전수 스캔 O(W·D)를 시작 정렬 + end 누적 최대 + bisect 색인으로 대체 | A | E1 | S | 통과+2차 | quick meeting과 quick suite는 0이다. 60분 model-free align 4.46 s(cProfile, 실제 약 2.3-3.4 s 추정)가 0.1 s 안팎이 되어 전체 74 s의 3-5 %가 준다. 비영어 100분 회의는 15-25 s 추정(미… |
| LDI-02 | 시작·로딩 | laya agent(`_AGENTS`)가 프로세스 끝까지 해제되지 않아 둘째 분석의 STT 동안 GPU에 남는다 | A | E1 | S | 통과+2차 | 측정된 항목(quick suite 6개, 파일당 프로세스 하나인 CLI)에서는 이득이 0이다. 한 프로세스가 둘째 파일을 분석할 때만 STT 구간의 CUDA 상주분이 줄어드는데, laya는 디스크에서 F16 0.60 GiB이고(registry 2절) encoder를 … |
| LDI-03 | 시작·로딩 | front의 import 구간 동안 cyclic GC를 멈춘다: 약 60만 객체가 쌓이는 동안 반복되는 full collection을 없앤다 | A | E0 | S | 통과+2차 | R42의 수치로 STT 이전 collector 시간은 (gen2 0.72-0.88 + gen0/1 0.37-0.45) - 0.29 = 약 0.8-1.0 s이다. freeze 직전의 full collection 1회(약 0.1 s)와 pause 해제 뒤 거대한 youn… |
| SML-04 | STT 모델 | aligner를 정렬 대상 segment가 처음 나올 때 load한다 (대상 언어가 없으면 load 1.38 s와 해제를 건너뛴다) | A | E0 | S | 통과+2차 | aligner 비대상 언어만 있는 파일에서 aligner load 0.7-1.4 s(R25의 run 안 plain timer 0.68 s, R122의 1.38 s)가 없어진다. quick suite 6개 항목은 모두 대상 언어라 0이고, 해제 쪽 gc/empty_ca… |
| DIA-03 | 화자 분리 | diarization이 구간 색인(정렬된 start, 누적 최대 end, 화자별 span·합, overlap)을 한 번 만들어 Context에 싣고 뒤 stage의 전체 훑기를 없앤다 | A | E0 | M | 통과+2차 | 노트북 profile의 4.37 s는 cProfile 포함값이라 실제는 60분(D 약 720)에 약 2 s로 본다. 실제 회의는 D가 5분에 146개(60분 약 1,750개)라 단어 수 x D가 60분에 약 1,500만 회, 100분에 약 4,600만 회가 되어 수 … |
| DIA-04 | 화자 분리 | 같은 파일을 다시 분석할 때 쓰는 diarization 결과 디스크 캐시(파일 stat + 모델 + 설정 key): hit이면 pyannote import, load, run을 모두 건너뛴다 | A | E1 | M | 통과+2차 | 재실행 hit에만 해당한다. 상한은 pyannote run 3.8 s + main의 대기 약 4 s = 7.8 s이지만 그 뒤에 숨어 있던 STT import(transformers 3.27 + Whisper modeling 0.56 s)가 VAD, LID와 GIL을… |
| DIA-05 | 화자 분리 | simple backend: 같은 길이의 창을 block으로 묶어 f0와 MFCC를 한 번에 계산하고 block을 `dsp.run_blocks` thread에 나눈다 | A | E1 | M | 통과+2차 | profile 60분 10.48 s 중 FFT 약 6.5 s는 일의 양이 그대로라 thread 4개로 약 1.8-2.2 s, 창당 overhead 약 3.5-4 s(f0 self 1.41 + mfcc self 1.59 + dct 0.33 + loop 0.13)는 약 … |
| DSP-03 | dsp·음질 | LevelMeter._true_peak: 2 s 블록 단위 건너뛰기를 sub-window 단위로 좁히고 FIR 설계를 한 번만 한다 | A | E1 | M | 통과+2차 | true peak 2.58 s/60분(16 kHz mono, laptop profile) 가운데 처리 비율 5-15 %(미측정)를 빼고 약 2.0-2.3 s/오디오 시간, 원본 rate x 채널에 비례(48 kHz stereo 약 12-14 s)한다. quick me… |
| DSP-04 | dsp·음질 | audio_quality가 전체 파일 float64 사본 x와 x_lvl을 단계 끝까지 붙잡는다 (float32 원본을 블록별로 변환하면 x64가 필요 없다) | A | E1 | M | 통과+2차 | 단계 안의 임시 메모리 산술은 맞다(60분 = 57.6M 표본 x 8 byte = 461 MB씩). 다만 quick suite의 peak RAM(2263-5289 MB)은 모델이 올라간 STT/DiCoW 구간에서 나므로 측정된 여섯 항목에서는 0 MB이고, 이득은 긴… |
| LME-01 | dsp·음질 | frame_signal의 전체 길이 np.pad 제거와 x, x_lvl 조기 해제로 prosody/audio_quality의 float64 피크를 배열 2개로 낮춘다 | A | E1 | M | 통과+2차 | 이득의 대부분인 pad 사본 제거 (1)은 DSP-02와 같은 변경이다. 고유분인 (2)는 hum이 검출된 파일에서만 child peak를 배열 3개에서 2개로 낮춘다(-8n byte, 100분 -768 MB): hum이 없으면 raw/intensity 시점에 x와 … |
| EVI-01 | 이벤트·상호작용 | AST 창 가지치기: anchor 창(5개마다 1개)으로 죽은 cell을 확정하고, 살아 있는 cell을 덮는 창만 forward한다 | A | E1 | M | 통과+2차 | 빠른 회의 상한 약 1.6 s(18 batch x 123 ms 중 최소 5 batch만 실행), 뜨거운 anchor 하나당 1 batch(0.12 s)씩 줄어 13개 이상이면 0이다. 뜨거운 anchor 비율은 측정된 적이 없다(config.py:455의 AMI re… |
| EVI-02 | 이벤트·상호작용 | AST의 load와 forward launch를 laya preload 시작 전에 main thread에서 끝내고, 단계 본체는 GIL 없는 `.cpu()` 대기만 하게 한다 | A | E1 | M | 통과+2차 | 상한은 약 1.3 s이다: AST load 2.05 -> 약 0.2 s로 1.8 s를 얻지만, 창 feature 0.46-0.53 s가 GPU와 겹치지 못하고 laya 시작 앞에 직렬로 들어간다. launch가 큐 한도나 Windows의 제출 방식 때문에 막히면 pr… |
| LGP-01 | 이벤트·상호작용 | 같은 프로세스의 두 번째 파일부터 AST, Laya, accent ECAPA가 STT 피크 구간 내내 카드에 남는다 | A | E0 | M | 통과+2차 | 둘째 run의 STT 구간에서 AST 약 172-186 MB(R18; registry 210행의 278 -> 478은 sentiment preload 옆의 값) + accent ECAPA(추정치, 근거 없음)는 내려갈 수 있다. laya는 agent가 torch 모듈… |
| MED-01 | 미디어·VAD | decode / extract_mp3의 블록 루프를 reader -> (LevelMeter // resampler) 스레드 pipeline으로 분리 | A | E0 | M | 통과+2차 | laptop profile의 measure_levels 3.78 s / 60분(16 kHz mono)을 48 kHz stereo 100분으로 환산하면 meter가 최대 약 38 s다(true peak는 조용한 block을 건너뛰므로 실제 음성에서는 더 작다). 절감은… |
| MED-02 | 미디어·VAD | MF 경로: AAC frame 하나(약 1,024 frame)마다 도는 Python / ctypes 연쇄를 32,768 frame 단위로 묶기 | A | E1 | M | 통과+2차 | 영상(과 MF로 읽는 audio) 입력에만 해당하고 quick suite에서는 0이다. 블록당 Python 비용 약 150 µs는 추정이며, sink writer의 encoder가 다른 thread에서 병목이면 wall 이득은 0에 가깝고 동기면 100분당 약 30 … |
| LOS-05 | OS·하드웨어 | analyze_on_msi.ps1이 실행마다 연결 7-8개를 열고 코드 전체를 다시 동기화한다 | A | E0 | M | 미완 | 연결 3-4개가 줄어든다. 연결 하나에 SSH 핸드셰이크와 원격 PowerShell 시작으로 0.3-1 s가 든다고 보면 사용자가 체감하는 종단 시간에서 1-4 s다(추정, 측정 필요). 코드가 바뀌지 않은 실행의 tar 왕복 시간도 더해진다. 분석 자체의 시간과 q… |
| LOS-06 | OS·하드웨어 | prosody 자식에게 오디오를 파이프로 복사한다: 긴 파일에서 오디오만큼의 RAM이 한 벌 더 든다 | A | E0 | M | 미완 | 실제 물리 RAM이 오디오 한 벌만큼 준다: 5분에 19 MB, 100분에 384 MB(float32 가정). 파이프 전송(100분에 수백 ms, 작성 스레드)도 없어진다. 단 하니스가 프로세스별 working set을 더하면 공유 페이지가 양쪽에 다 잡혀 수치는 줄… |
| SML-01 | STT 모델 | _GraphGreedy step cache를 n + max_new_tokens(448) 대신 n + 예산 G로 잡고, 넘칠 때만 상태를 옮겨 키운다 (Granite 3행에서 peak CUDA 약 … | A | E1 | M | 통과+2차 | 30 s chunk 3행에서 (832-576) x 81,920 B x 3 = 62.9 MB(G=192), G=256이면 47.2 MB이다. 짧은 발화 4행 step(640 -> 384)은 83.9 MB까지 줄어든다. 속도 0.15-0.3 s는 R101의 noise 수… |
| SMW-01 | STT 모델 | `_score`가 generate prefill이 `step.cross`에 써 둔 cross-attention K/V를 다시 계산한다 (pass당 GEMM 64개) | A | E1 | M | 통과+2차 | K/V GEMM 64개는 약 315 GFLOP로 encoder(약 2.26 TFLOP, 220 ms)의 14 %이고 pass당 15-30 ms이다. `_score` 단가 59 ms(fleurs_ja 2.20 s / 37회) 안에 들어간다. fleurs_ja는 37회로… |
| SMW-02 | STT 모델 | beam step과 sampling step이 같은 clip의 cross K/V를 각자 246 MB씩 들고, 같은 encoding의 generate마다 prefill이 K/V를 다시 쓴다 | A | E1 | M | 통과+2차 | cross K/V 한 벌은 64 x [1,20,1500,64] fp16 = 246 MB로 맞다. beam step과 sampling step이 공존하는 구간이 peak인 항목(Whisper만 도는 fleurs_ja 4166 MB가 유력, 측정 필요)에서 -246 MB… |
| LGP-07 | STT 라우팅 | cold run에서 다음 route 모델의 checkpoint를 GPU-bound 구간에 page cache로 미리 읽는다 | A | E0 | M | 통과+2차 | warm run은 0이다. cold run의 상한은 읽는 bytes / NVMe 속도 - bytes / page-cache 속도(4.47 GB/s, R24)이다. 약 17 GB를 2-3 GB/s로 읽는다고 가정하면 약 2-5 s이나, MSI의 NVMe 속도와 재부팅 … |

**P1: 그 밖의 영향 S·A, 그리고 영향 B 중 E0·E1이면서 공수 S 이하 (69건)**

| ID | 영역 | 제목 | 영향 | 정확성 | 공수 | 검증 | 기대 효과 |
|---|---|---|---|---|---|---|---|
| LOS-02 | OS·하드웨어 | CPU 전용 모드에서 silero import의 set_num_threads(1)이 모든 모델 단계를 1스레드로 묶는다 | S | E3 | S | 미완 | 측정 필요. GEMM / convolution이 지배하는 모델 추론은 물리 코어 6개에서 1스레드보다 몇 배 빠를 것으로 본다. MSI에서 `device: cpu`로 quick suite의 한 항목(예: fleurs_en_us)을 N=1과 N=6으로 재면 된다. |
| LCP-01 | 오케스트레이션 | 여러 파일을 한 프로세스에서 처리하는 배치 모드: 둘째 파일부터 import, 상주 모델 load, 프로세스 시작/종료를 다시 내지 않는다 | S | E1 | L | 통과+2차 | 배치 모드의 둘째 파일부터 회의 약 8-10 s(front 14.26 → 약 5.9 s 의 −8.4 s 가 대부분)다. 11 s 중 시작/종료 1.3 s 는 프로세스 시작부터 재는 front 와 일부 겹치고, laya 상주분 −2.1 s 는 CUDA 상주를 풀지 않으… |
| FTS-24 | 개발 루프 | [E3, 궤적 변경] window 목표 길이가 uniform(8, 30) s라서 30 s 고정 encoder pass의 약 40-45 %가 padding이다 | A | E3 | M | 미완 | min_window 24이면 평균 약 24.5 s로 step당 오디오가 약 1.4-1.5배가 되고 epoch당 GPU 시간이 그만큼 준다(정적 추정). 정확도 영향은 모른다. |
| RUN-01 | 오케스트레이션 | 긴 파일: pyannote load가 끝나는 즉시 diarization의 pyannote 실행을 그 thread에서 시작해 VAD, audio_quality, language_id와 겹친다 | A | E1 | L | 통과+2차 | 선형 외삽으로 100분에서 겹치는 것은 주로 CPU 단계인 VAD + audio_quality 약 68 s 와 pyannote 실행 76 s 다. 이득은 40-65 s(wall 의 약 3-4 %)로 추정한다. language_id 는 같은 기본 CUDA stream … |
| STA-03 | STT 라우팅 | catch-all Whisper의 chunk를 idle 검출 Whisper로 먼저 디코드하고 수용은 제 차례로 미룬다 (sparse 재디코드가 불가능함이 증명될 때만) | A | E1 | L | 통과+2차 | 해당 파일에서 Whisper 재load 1.06-1.36 s [R117] + release 약 0.15 s(0.92 s / 6회) = 약 1.2-1.5 s이다. quick meeting은 10 s 이상 catch-all chunk가 있어 0이다. quick suite… |
| DIA-01 | 화자 분리 | pyannote community-1 추론을 in-house port로 옮겨 pyannote.audio import chain(7.8 s)을 프런트 임계 경로에서 없앤다 | A | E1 | XL | 통과+2차 | 상한은 pyannote 전용 GIL 작업량이다. chain 7.8 s 중 torch 1.20, sympy 0.65, networkx 0.34, pandas 0.46은 torch._dynamo와 transformers 쪽으로 옮겨갈 뿐이고(R7, R8), 이름이 확인된… |
| DEV-07 | 개발 루프 | test_tfimport의 실제 transformers 왕복 검사에서 'off' 프로세스를 'stored'와 동시에 띄운다 | B | E0 | XS | 미완 | 프로세스 하나의 시간 (transformers import 3.27 s [§6-14] + 구조 계산)만큼, MSI에서 약 4-8 s (135 s의 3-6 %). 측정 필요. |
| DEV-08 | 개발 루프 | scr_test.ps1: pyc와 pytest rewrite 캐시를 scratch 밖에 유지하고 --durations를 남긴다 | B | E0 | XS | 미완 | 측정 필요. 정적 추정으로 컴파일 + rewrite 약 2-5 s가 게이트마다 줄어든다. durations 기록은 DEV-01, 02, 06, 07의 측정 기반이 된다. |
| DEV-10 | 개발 루프 | score_meeting.score가 같은 R 대 H 정렬을 두 번 계산한다 | B | E0 | XS | 미완 | `score`의 DP 3회분 중 1회 (약 1/3)를 없앤다. W 약 1만인 회의에서 약 1 s, full suite 비교 (회의 6개 x 2 arm)에서 수 초이다. quick 회의에서는 수십 ms이다. 측정 필요. |
| DEV-11 | 개발 루프 | 회의 채점의 단어별 정규화기 호출을 memo하고 두 arm이 참조 토큰을 공유한다 | B | E1 | XS | 미완 | 측정 필요 (단어 1개 호출 비용 미측정; 정적으로 수십 µs). W 약 1만 회의에서 호출 약 4만 회 (2 arm)가 고유 텍스트 수로 줄어든다. 회의당 약 1-2 s를 기대한다. |
| DEV-12 | 개발 루프 | run_asr의 STT 단계에 runner의 gc freeze를 적용한다 (open lead 19) | B | E0 | XS | 미완 | 측정 필요. 회의에서 freeze 뒤 STT 구간 GC가 0.29 s이다 [TIME BUDGET]. run_asr 세션의 freeze 전 GC 시간은 재지 않았다 (`gc_meas.ps1`로 측정). 세션당 0.x s 수준을 기대한다. |
| FTS-04 | 개발 루프 | LoRALinear.forward의 fp32 올림 cast는 autocast 안에서 곧바로 bf16으로 되돌려지는 죽은 일이다 | B | E1 | XS | 미완 | 측정 필요. 정적 추정: encoder만 sample당 forward 한 번에 약 3.3 GB의 메모리 쓰기 + 모듈당 kernel 2개가 줄고, 재계산과 backward까지 약 3배이다. step의 2-5 % 수준으로 본다. fc2 입력의 fp32 임시 텐서(sam… |
| FTS-11 | 개발 루프 | cv_prepare.round_robin이 깊이마다 모든 화자를 훑는다: O(Sp × Dmax) | B | E0 | XS | 미완 | Sp × Dmax 항이 없어진다. 예: 8만 화자 × 3만 깊이 = 2.4 × 10^9 반복 × 약 50 ns = 약 2분. 작은 언어에서는 0에 가깝다. 측정 필요. |
| FTS-12 | 개발 루프 | stream 모드의 tarfile이 지나간 모든 member의 TarInfo를 쌓는다(Python 3.12): 큰 archive에서 RAM이 GB 단위로 는다 | B | E0 | XS | 미완 | 측정 필요. 정적 추정: M × 약 0.5-1 kB이므로 M = 150-240만(English)에서 약 1-2 GB이다. 작은 언어에서는 수십 MB이다. |
| FTS-14 | 개발 루프 | ecapa_finetune이 test 파형 전체를 학습 전에 decode해서 학습 내내 RAM에 둔다 | B | E0 | XS | 미완 | 측정 필요. 정적 추정: 9,600 clip × 평균 5 s × 64 kB/s = 약 3 GB의 학습 중 RAM이다(실제 clip 수는 data 폴더의 stats.json에 있다). 첫 step까지의 시간도 그 decode만큼 줄지만 총 시간은 같다. |
| FTS-15 | 개발 루프 | accent_norms: 화자마다 Vad()를 새로 만들어 Silero를 다시 load하고, worker마다 Prosody thread 4개가 겹친다 | B | E1 | XS | 미완 | 측정 필요. (화자 수 - worker 수) × `load_silero_vad()` 시간에 과다 thread 해소분이 더해진다. 화자 1,900명에서 load가 0.1-0.3 s이면 CPU 3-10분이다. |
| FTS-16 | 개발 루프 | tarfile stream의 읽기 block이 10 kB 기본값이다: 수십 GB pass에서 Python 루프와 os.read가 수백만 번 돈다 | B | E0 | XS | 미완 | 측정 필요. 정적 추정으로 pass 시간의 10-25 %이다(block 수가 1/6-1/25로 줄고, member당 복사가 조금 는다). |
| DIA-06 | 화자 분리 | simple backend: 창마다 다시 만드는 상수(`_dct_matrix`, `np.hamming`, 프레임 index 격자, n_fft)를 lru_cache로 재사용한다 | B | E0 | XS | 통과 | `_dct_matrix` 12,264회 0.328 s(노트북 profile 60분)에 hamming, index 격자 2개, n_fft 계산 약 30-35 µs x 12,264 = 약 0.4 s를 더해 60분당 0.5-0.7 s(profiler 포함), profile… |
| ECA-05 | 언어 ID | k=1 conv 16개 앞의 0-padding reflect 복사를 생략하고 padding 계산을 생성자로 옮긴다 | B | E1 | XS | 통과 | conv 38개 중 k=1은 16개가 맞다(SERes2Net 3블록 x 4 + mfa + asp.tdnn + asp.conv + fc). 16/316 = 5 %, 창당 약 0.7 ms로 meeting lid host 0.07 s(wall에는 그 이하), set당 0.… |
| ECA-07 | 언어 ID | frame 수마다 생기는 cuFFT plan: 단계 끝에서 plan cache를 비우고 생성 비용을 측정한다 | B | E0 | XS | 통과 | 확인 불가다. frame 수는 min_segment_sec 1.0 / window_sec 3.0(config.py:358-359)에서 101-301의 최대 201가지가 맞고, plan당 workspace를 0.3-1 MB로 가정하면 meeting(103창)은 30-1… |
| LME-11 | 미디어·VAD | 스테레오 downmix의 중복 전체 길이 사본 2개를 없앤다 | B | E1 | XS | 통과 | 스테레오 입력에서만 전체 길이 pass 2회와 할당 2회가 줄어 100분에 약 0.1-0.3 s다(정적 추정). 동시에 사는 임시 배열은 최대 2개라 순간 사용은 배열 1개분(분당 3.84 MB: 5분 -19 MB, 100분 -384 MB)만 줄고, mono 입력과 … |
| MED-06 | 미디어·VAD | sha256_of를 decode와 겹치는 스레드로 옮기고 hashlib.file_digest로 교체 | B | E0 | XS | 통과 | 해시 시간 전체가 decode 뒤로 숨는다: 약 10 MB 입력(quick meeting으로 가정) 0.01-0.04 s, 100분 mp3(100-240 MB) 0.1-0.6 s, 1 GB 영상 0.5-2.5 s(SHA 확장이 없고 throttling된 CPU면 최대… |
| SPK-05 | DiCoW·align | speaker_stt 교체 단계의 `_diarized` 전방 스캔 O(N·D)를 end 누적 최대 + searchsorted 한 번으로 대체 | B | E1 | XS | 통과 | quick meeting(N 약 100, D 약 150-200)에서는 약 1 ms로 측정 불가 수준이다. 100분 회의에서 N·D/2 약 3백만 generator step x 약 0.1 us = 0.2-0.5 s(정적 추정, 미측정)이고 3시간 파일은 제곱으로 늘어 … |
| SPK-06 | DiCoW·align | `nearest_speaker`의 전수 `_gap` 스캔을 색인 후보(±max_gap) 안의 같은 루프로 축소 | B | E1 | XS | 통과 | quick suite는 0이다. 100분 비영어 회의에서 겹침 없는 단어 450개 × D 3,000 × 약 0.25 µs = 0.3 s 안팎(가정 기반, 미측정)이다. 합성 60분 프로파일에서는 `nearest_speaker`가 상위 목록에 없어(0.08 s 미만) … |
| SMW-09 | STT 모델 | suppress-token mask를 generate 호출마다 `torch.isin`으로 다시 만든다: 호출 간 cache | B | E1 | XS | 통과 | generate 호출당 isin 2회(약 2.1 ms + 시작 mask 소량)이다. meeting은 Whisper generate 23회 + DiCoW 4 batch와 fallback으로 약 0.06 s, fleurs_ja는 80-100회로 약 0.2 s이다. loo… |
| DEV-06 | 개발 루프 | model-free 파이프라인 전체 실행 약 37회 중 같은 입력/같은 구성의 실행을 재사용한다 | B | E1 | S | 미완 | 측정 필요. laptop profile (2분에 약 2 s)로 30초 실행 1회 약 0.4-0.5 s라면 (1)+(2)로 약 1.5-2.5 s, (3)까지 하면 약 4 s를 더 줄인다. |
| DEV-09 | 개발 루프 | align의 행 kernel을 int32 + uint8 코드 + out= 버퍼로 바꾼다 (같은 정수 연산) | B | E1 | S | 미완 | 측정 필요. 메모리 이동이 절반 이하로 줄어 큰 스트림 (W 약 1만)에서 약 1.5-2.5배를 기대한다. full suite 비교 (회의 6개 x DP 7회분)에서 수 초에서 십수 초이다. quick 회의 (W 약 900)에서는 수십 ms이다. |
| DEV-13 | 개발 루프 | ab_suite에 두 arm을 항목별로 교대 실행하는 모드를 넣는다 (6개 항목 전체) | B | E0 | S | 미완 | 초 단위 이득이 아니다. 같은 검사를 유지하면서 drift (9-10 %)가 항목 차이에서 상쇄되어 1-2 % 변경의 판정에 필요한 반복이 줄어든다. 대신 판정마다 base를 다시 돌린다 (round당 +약 307 s). 실효는 측정 필요. |
| FTS-02 | 개발 루프 | whisper_eval은 결과를 끝에서만 쓰므로 중단되면 그때까지의 decode를 전부 잃는다: 행 단위 append와 resume | B | E1 | S | 미완 | 중단 한 번당 이미 끝낸 clip 수 × clip당 decode 시간(encoder 약 0.25 s + beam step 17 ms × token 수)을 다시 쓰지 않는다. 중단이 없으면 0이다. 중단 빈도는 MSI 작업 로그로 확인해야 한다. |
| FTS-06 | 개발 루프 | whisper_lora.evaluate가 호출마다 worker를 spawn하고 고정 dev window 120개를 다시 decode한다. 마지막 평가는 같은 가중치로 두 번 돌 수 있다 | B | E0 | S | 미완 | 평가 한 번당 worker 시작(torch import 약 2.1 s + transformers import 약 3 s, registry의 import 수치) + 첫 batch 대기 = 약 5-10 s의 GPU 유휴가 없어진다. 횟수는 P/eval_every + 2이… |
| FTS-07 | 개발 루프 | 중단 신호는 optimizer step 뒤, 평가 뒤에만 확인되고 Windows의 강제 종료는 잡지 못한다: 최대 ckpt_every step의 학습을 다시 해야 한다 | B | E0 | S | 미완 | 강제 종료 한 번당 평균 ckpt_every/2 = 100 step의 재계산이 없어진다(MSI에서 step 하나는 window 16개의 forward/backward). Spot의 30 s 예고 안에 평가(window 120개)를 기다리지 않게 된다. MSI runn… |
| FTS-08 | 개발 루프 | checkpoint 뒤의 --sync-cmd가 학습 루프를 막는다(약 566 MB 업로드 동안 GPU 유휴) | B | E0 | S | 미완 | 주기 checkpoint 수 × sync 시간이다. sync 시간은 train.log의 `checkpoint ...` 줄과 `sync rc` 줄의 시각 차이로 바로 읽을 수 있다(MSI와 GCP 로그, 저장소에는 없음). 측정 필요. |
| FTS-09 | 개발 루프 | 시작과 resume마다 모든 clip을 느린 WhisperTokenizer로 다시 token화한다(모델을 GPU에 올린 뒤) | B | E0 | S | 미완 | K × clip당 encode 시간이다. 300 h cap(약 20만 clip)에서 clip당 0.2-1 ms로 잡으면 시작마다 40-200 s이다. 측정 필요: `Clips` 생성 전후에 timer를 둔다. |
| FTS-10 | 개발 루프 | ecapa_embed: chunk의 mp3 decode와 GPU encode가 번갈아 돌아 서로를 기다린다 | B | E0 | S | 미완 | split마다 약 min(decode_s, encode_s)이다. 두 값은 MSI의 `<out>/<locale>/info.json`에 이미 있다(저장소에는 없음). 측정 필요. |
| FTS-13 | 개발 루프 | cv_prepare가 TSV 원문과 validated 전체 행 dict를 추출 pass가 끝날 때까지 들고 있다 | B | E0 | S | 미완 | 측정 필요. 확실한 몫은 TSV 원문이다(문자열 안에 Latin-1 밖 문자가 있으면 문자당 2-4 B: English validated.tsv는 수백 MB -> 0.5-2 GB). 여기에 걸러진 행의 dict와 안 쓰는 열의 문자열이 더해진다. |
| DIA-02 | 화자 분리 | pyannote load 중 lightning `load_from_checkpoint`의 `inspect.stack()` 2회(0.58 s, realpath 0.38 s 의심)를 context 0… | B | E0 | S | 통과 | R29의 분해(1.16 + 1.17 + 0.58 = 2.91 s)가 이미 합계 2.78 s를 넘으므로 realpath 0.38 s는 inspect.stack 0.58 s 안의 값이고, 상한은 0.9 s가 아니라 0.58 s(profiler 포함, new3/new4 시… |
| DIA-07 | 화자 분리 | pyannote reconstruct(회의 0.13 s, T에 선형)의 프레임별 Python loop와 버려지는 exclusive diarization을 확인하고 vectorized 대체물을 설치… | B | E1 | S | 통과 | 상한은 reconstruct 0.13 s(회의)다. 프레임 약 17,600개에 프레임당 2-3 µs로 보면 loop가 호출당 0.04-0.06 s이고 exclusive용으로 두 번 돌면 0.08-0.12 s라 대부분일 수 있으나 추정이다. T에 선형이라 100분에 최… |
| DIA-12 | 화자 분리 | simple backend: smoothing과 구간 병합의 영역별 `np.where`(O(R·n))와 위치별 `np.unique`를 경계 배열과 배열 비교로 바꾼다 | B | E1 | S | 통과 | `_mode_filter_labels` 0.257 s(profile 60분, `np.unique` 약 1.1만 회)가 거의 사라지고 `np.where` 570 x 2회 x 약 15 µs = 약 17 ms와 병합 loop 수 ms가 더해져 60분당 약 0.2-0.3 s… |
| DSP-05 | dsp·음질 | f0_track이 에너지 gate 아래라 유성이 될 수 없는 프레임에도 NCCF를 계산한다 | B | E1 | S | 통과 | f0_track 4.4 s/60분(laptop, 1 thread, profiler)에 gate 아래 비율 g(회의 0.2-0.4 추정, 미측정)를 곱해 0.9-1.8 s/오디오 시간의 CPU다. 4 thread에서는 wall 0.3-0.6 s이고, GPU 경로에서는 … |
| DSP-07 | dsp·음질 | _nan_median_filter가 np.nanmedian(axis=1)의 masked-array 경로를 타고, 전부 NaN인 창마다 warning 호출이 일어난다 (결과는 유성 프레임에서만 쓰인… | B | E1 | S | 통과 | 60분은 36만 프레임이고 all-NaN 창이 40-60 %면 warn 호출 15만-20만 회 × 1-2 µs = 0.2-0.4 s에 masked median 약 0.1 s가 더해져 CPU 0.2-0.5 s/오디오 시간이다. quick meeting에서는 child … |
| DSP-08 | dsp·음질 | audio_quality의 hum 검출은 x만 필요하다: dc_block / level track / Welch 옆 thread로 옮긴다 | B | E0 | S | 통과 | quick meeting의 0.1 s는 wall로는 0이다: front가 pyannote 대기(약 3.8 s)에 묶여 있어 main 시간을 줄여도 대기가 늘 뿐이다. 긴 파일에서는 hum 1.66 s/60분(laptop profile, 1799 segment x 약 … |
| DSP-09 | dsp·음질 | _welch_sum의 블록은 서로 독립이다: run_blocks로 계산하고 블록 순서대로 누적한다 | B | E0 | S | 통과 | quick suite에서는 0이다: 5분 파일의 hum Welch는 149 segment로 블록 1개이고, audio_quality 조각(nperseg 512)은 4.1 s보다 긴 조각만 블록이 2개 이상이다(60분 profile: _welch_sum 1859회에 블… |
| LCP-06 | dsp·음질 | audio_quality 를 `_Beside` thread 로 돌려 diarization 과 language ID 옆에 둔다 (prosody child 시작 전에 join) | B | E0 | S | 통과 | quick suite는 0 s로 본다: meeting의 Diarization 7.59 s 중 pyannote 실행은 3.76-3.81 s이고 나머지 약 3.8 s가 import/load 대기라, main에서 0.42 s를 빼도 그 대기가 그만큼 늘 뿐이다. impor… |
| EVI-04 | 이벤트·상호작용 | `overlaps_with`의 전체 쌍 탐색 O(N^2)을 시작 시각 정렬 + 끝 시각 heap sweep으로 바꾼다 | B | E1 | S | 통과 | 노트북 60분(N = 993)의 이차 부분은 cProfile 아래 `_overlap` 0.454 s + comprehension 자체 시간 약 0.2 s 이하 = 0.5-0.65 s이고, 프로파일러 배율 1.3-2x를 빼면 실제 약 0.3 s로 본다. N^2으로 늘어… |
| ECA-04 | 언어 ID | 전 길이 입력의 mask 연산을 건너뛰고(norm, SE×3, ASP) mask를 forward당 한 번만 만든다 | B | E1 | S | 통과 | 없어지는 kernel을 다시 세면 norm 약 11 + SE 6 x 3 + ASP 약 8 = 약 37개로 316의 11-12 %, 창당 약 1.5 ms다. meeting은 lid host 0.16 s이지만 import 대기 구간 안이라 wall 이득은 0.05-0.1… |
| MED-07 | 미디어·VAD | LevelMeter의 true peak와 loudness + clipping을 서로 다른 소비자로 분리 | B | E0 | S | 통과 | profile의 2.58 s는 모든 2 s block을 resample한 합성 음성 값이고, 실제 녹음은 dsp.py:732의 skip으로 더 적게 든다. 16 kHz 5분은 0.05 s 이하다(MSI ingest 전체가 0.16-0.24 s, critical pat… |
| MED-08 | 미디어·VAD | mp3 전체 frame scan이 중복: probe와 _open_miniaudio가 각각 실행하고, 영상 경로의 probe(dst)는 쓰지 않는 duration을 위해 실행 | B | E1 | S | 통과 | scan 1회는 240 MB를 page cache에서 읽고 frame header 약 25만 개를 넘기는 일이라 0.1-0.3 s로 추정한다(미측정). 100분 mp3 입력은 1회(0.1-0.3 s), 100분 영상은 2회(0.2-0.6 s)가 줄고, wav / fl… |
| LOS-08 | OS·하드웨어 | Defender 실시간 검사가 import / 프로세스 시작 / 임시 mp3에 주는 비용이 측정된 적이 없다 | B | E0 | S | 미완 | 측정 필요. 상한은 위 세 수치의 합(약 8 s)의 일부다. 검사 몫이 작게 나오면 이 항목은 닫는다. |
| LOS-09 | OS·하드웨어 | CUDA 동기화 대기가 기본 spin 정책이면 STT 내내 코어 하나가 헛돌며 열을 보탠다(실험 항목) | B | E0 | S | 미완 | 측정 필요. 효과는 두 방향이다. CPU 시간이 수십 초 줄고 열이 줄어 GPU 클럭이 오를 수 있다. 반대로 동기화마다 깨어나는 지연이 붙는다. launch에 묶인 language ID(14 ms window에 동기화 4회)에서는 수 % 느려질 수 있다. |
| LCP-04 | 오케스트레이션 | laya preload 를 prosody 자리 대신 speaker_stt 시작으로 옮겨 DiCoW encoder 의 GPU 대기 안에 넣는다 | B | E0 | S | 통과 | 상한은 tail 의 audio_events 4.89 → 약 2.8 s (−2.1 s)이고, 여기서 laya tokenizer 의 GIL 점유 1.0-1.6 s 가 DiCoW 의 Python 구간에 떨어지는 만큼과 capture 보호 lock 의 대기를 뺀다. 순이득은… |
| LCP-07 | 오케스트레이션 | ingest 를 `import torch` 와 prefetch 뒤에 직렬로 두지 않는다: probe 가 통과하면 decode 와 겹친다 | B | E0 | S | 통과 | quick suite 는 0 이거나 약간 손해다. mp3 ingest 가 0.16-0.24 s 뿐이고, R10 의 v1torch(torch 만 thread 에서 import)는 meeting +0.66 s, mix_de +0.10 s 였다. 긴 오디오는 main 경로… |
| LME-08 | 오케스트레이션 | gc.unfreeze를 build_output 뒤로 옮기고 단발 CLI에서는 freeze를 유지한 채 종료한다 | B | E0 | S | 통과 | (a) unfreeze 를 뒤로 옮기는 부분은 LCP-12 와 같다(meeting 0, 100분 0.15-0.4 s). (b) 종료 시 수집 생략은 60만 객체 walk 1-3회, 회당 0.15-0.18 s 로 fresh CLI wall 0.15-0.5 s 추정이며 … |
| RUN-06 | 오케스트레이션 | CLI 종료 비용: 출력 기록 뒤 `gc.freeze()`로 종료 시 전체 수집을 건너뛰거나, 진입점 wrapper에서 flush 후 `os._exit`한다 | B | E0 | S | 통과 | 상한은 기록의 'start-up and exit 1.3 s'에서 interpreter 시작분을 뺀 값이다. (a)는 종료 시 전체 수집 2-3회 x 약 0.07 s(freeze 전 1.40 s / 19회 기준) = 0.15-0.25 s, (b)는 모듈 해체까지 더해 … |
| VQP-09 | 운율·음성품질 | _periodicity가 30 s block의 frame 전부를 한 번에 FFT한다: 행 묶음(예: 256)으로 나눠 임시 메모리와 캐시 부담을 줄인다 | B | E1 | S | 통과 | 16 kHz 30 s block에서 스레드당 동시 임시는 약 107 MB다(frames 13 + seg 13 + spec / ref 각 13.9 + irfft 13.8 + seg*seg / cumsum / sq 각 13 + den 계열). 제안대로면 L310의 fra… |
| SPK-04 | DiCoW·align | align 규칙 2의 `_cover_ratio`: 호출마다 화자 구간 추출 O(D) + `union_spans` 재정렬을 화자별 병합 구간 캐시 + bisect로 대체하고 재시작 루프의 재계산을 … | B | E1 | S | 통과 | quick suite는 0이다. 호출당 약 0.4 ms(D 3,000: 목록 생성 0.18 ms + 정렬·병합 + 합)는 타당하지만 호출 수가 미측정이다: `_cover_ratio`는 run이 2개 이상인 세그먼트의 짧은 run에서만 불리고 재시작은 세그먼트(단어 수… |
| LDI-06 | 시작·로딩 | CLI 종료의 interpreter teardown을 줄인다: 출력 기록 뒤 `gc.disable(); gc.freeze()`, console script에서는 flush 뒤 `os._exit` | B | E0 | S | 통과 | registry의 1.3 s는 시작과 종료의 합이고 분할은 측정된 적이 없다. 시작 몫을 빼면 종료는 1 s 미만이 상한이며, 1단계(freeze)는 종료 시 full collection 2회분인 0.1-0.4 s, 2단계(os._exit)까지 합쳐 0.3-0.9 s… |
| LDI-08 | 시작·로딩 | `import torch`(`_resolve_device`)를 thread로 돌리고 그동안 메인 thread가 ingest를 수행한다 | B | E0 | S | 통과 | quick meeting의 ingest는 3.9-4.1 s 구간의 약 0.2 s이므로 prefetch 시작이 최대 0.2 s 앞당겨진다(wall의 약 0.3 %로 A/B 잡음 아래). 긴 mp3나 Media Foundation 변환을 거치는 입력에서는 decode 시… |
| LDI-10 | 시작·로딩 | 한 run 안에서 같은 repo의 Whisper processor를 두 번 만들지 않는다 (detection load와 route load) | B | E1 | S | 통과 | 0.24 s는 cProfile 수치(R26)라 plain으로는 0.1-0.15 s로 추정한다. route용 Whisper load 1.22 s 안의 일부이고 메인 thread 임계 경로이다. Whisper가 두 번 load되는 파일(quick meeting, ls_o… |
| LDI-11 | 시작·로딩 | analyze_on_msi.ps1의 SSH 연결 7-8회를 3회로 줄이고 코드가 같으면 sync를 건너뛴다 | B | E0 | S | 통과 | 제품 파이프라인의 wall(quick suite 307 s)에는 한 푼도 들어가지 않고 laptop에서 MSI로 분석을 보내는 dev-loop에만 해당한다. 연결 7회(-KeepMp3 8회)에서 3회로 줄면 handshake 4-5회와 원격 PowerShell 기동 … |
| LGP-10 | STT 모델 | 같은 repo의 WhisperProcessor를 load마다 다시 만든다 (회의당 2회, minority redecode 시 3회) | B | E1 | S | 통과 | R26의 0.24 s는 `_fastload` 이전 cProfile 값이다. tokenizer parse가 대부분 Rust 쪽이라 profiler 팽창이 작다고 보면 plain으로 재load당 0.1-0.2 s이다(추정, 미측정). meeting, fleurs_en, … |
| LGP-13 | STT 모델 | `_trim_cuda_cache`가 batch마다 캐시를 비워 같은 shape의 다음 batch가 다시 할당한다 (비용 미측정) | B | E0 | S | 통과 | 측정값이 없다. 간접 상한: `Stt._release`(gc + empty_cache)가 6회 0.92 s이고 gen2 수집이 회당 약 0.04 s이므로, 모델 전체를 비우는 empty_cache도 0.1 s 안팎이다. 1-2 GB cache의 trim과 재할당은 b… |
| SMW-12 | STT 모델 | beam 순서가 그대로인 step에서도 self-attention cache reorder graph를 replay한다 | B | E0 | S | 통과 | meeting의 beam step 약 690개의 reorder replay 합은 약 0.9 s(R81의 0.89-2.44 ms)가 상한이다. 항등 비율 p에서 0.9p s를 벌고 비항등 step마다 추가 sync 0.05-0.15 ms를 낸다: p = 0.3이면 약 … |
| LGP-11 | STT 라우팅 | release의 `empty_cache`를 다음 load의 processor 로드와 겹친다 | B | E0 | S | 통과 | release 1회는 0.92/6 = 약 0.15 s이고, gc.collect 몫을 R42의 gen2 평균(0.72-0.88 s / 19회 = 약 0.04 s)으로 추정하면 empty_cache와 삭제 몫은 회당 최대 약 0.11 s다. 뒤에 processor 로드가… |
| STA-05 | STT 라우팅 | 보관 encoding 32개의 한도가 coalesce로 사라질 chunk에도 쓰인다: 긴 파일에서 encoder 재실행이 남는다 | B | E1 | S | 통과 | 되찾는 slot당 약 0.22 s이고 상한은 32개 × 0.22 ≈ 7 s다. 실제 값은 '32개가 찬 뒤에도 살아남는 chunk 수'와 'coalesce로 버려진 보관 수' 중 작은 쪽에 달려 있어 긴 파일의 실측 없이는 확인 불가다. quick suite는 0 s… |
| STA-06 | STT 라우팅 | 같은 Whisper를 한 실행에서 2-3번 올릴 때 processor를 매번 다시 만든다 | B | E1 | S | 통과 | Whisper 재load당 최대 0.24 s다. 이 수치는 `_fastload` 이전의 cProfile 값이라(R26) plain timer로는 더 작을 수 있다. quick meeting은 재load 1회(1.22 s 안)이므로 약 0.1-0.24 s이고, mino… |
| STB-03 | STT 라우팅 | `plan_chunks`의 조각별 전수 스캔 셋(`_speaker_at` O(P·D), `_inherit_posteriors` O(Pu·Pk), `span_language` O(P·Ls))을 bi… | B | E1 | S | 통과 | `_speaker_at`만 100분 회의에서 P·D ≈ 5-12백만 회 × 0.3-0.4 µs ≈ 1.5-5 s이고 길이의 제곱으로 는다(P, D는 quick 회의의 추정치를 20배씩 늘린 가정이며 미측정). `_inherit_posteriors`는 0.05-0.5 … |
| STB-04 | STT 라우팅 | 감지 pass의 언어 순위를 `_Pass`에 보관해 같은 청크의 강제 언어 veto와 무강제 decode가 decoder step을 다시 돌리지 않게 한다 | B | E1 | S | 통과 | 없어지는 것은 decoder 1 step, softmax, `.cpu()` 동기화로 호출당 약 15-30 ms다(251 ms − encoder 약 220 ms; 이 경로에서 feature는 이미 다시 만들지 않는다). 회의에서는 veto 2회와 무강제 decode 최… |
| LME-04 | 텍스트 | 꼬리 스테이지 모델이 프로세스 수명 동안 GPU에 남는다: 같은 프로세스의 두 번째 run()에서 STT 피크가 6 GB를 넘을 수 있다 | B | E0 | S | 통과 | 단발 CLI 실행(저장소에서 run()을 부르는 유일한 경로인 cli.py:53)에서는 0 s, 0 MB다. 한 프로세스의 두 번째 run()에서는 종료 시 잔류 1660 MB 중 pyannote와 LID 몫을 뺀 약 1.4-1.5 GB가 STT 피크 4836 MB에… |
| LXS-03 | 텍스트 | text_metrics가 창·조각마다 전체 span 목록을 subtract_spans로 재정렬·주사한다: _rate_curve와 음향 음절 경로의 남은 초선형 항 | B | E1 | S | 통과 | 영어 60분에서는 프로파일 상한(subtract + union 약 0.11 s, 프로파일러 포함) 안의 약 0.05-0.1 s다. 계수기 없는 언어의 회의에서는 시간당 약 0.5-1.6 s, 100분에서 1.3-4.5 s(T²)로 추정하며 미측정이다. quick su… |

**X: 조건부 (E3, A/B 규칙으로 동등 이상이 증명될 때만) (14건)**

| ID | 영역 | 제목 | 영향 | 정확성 | 공수 | 검증 | 기대 효과 |
|---|---|---|---|---|---|---|---|
| LGP-03 | 미디어·VAD | CPU-only 모드에서 silero import가 남긴 torch 1-thread 설정이 모든 모델 forward에 상속된다 | S | E3 | S | 조건부+2차 | GPU 모드(측정된 예산 전부)와 model-free에서는 0이다. CPU-only 모드에서 전제(R41)가 맞으면 행렬곱 위주 forward가 1 -> 6 core로 수 배 빨라질 수 있으나, CPU-only 기준 측정이 전혀 없어 수치는 확인 불가다. |
| SML-03 | STT 모델 | SML-01로 줄어든 cache 메모리로 Granite 4행 step을 같은 CUDA 예산 안에서 돌린다 | A | E3 | S | 조건부+2차 | R102 sweep의 3행 17.4 s 대 4행 16.4 s(-5.7 %)를 meeting의 Granite batch 11.95 s에 적용하면 약 0.6-0.7 s이다. FLEURS/LibriSpeech 같은 짧은 발화는 오늘도 cap이 4행(640 position)… |
| LGP-06 | STT 라우팅 | LGP-02로 생긴 여유에 Granite 4-row step을 넣는다 (E3, A/B 필수) | A | E3 | S | 조건부+2차 | 상한은 Granite batch 11.95 s x 6.4 %(R101 sweep 17.3 → 16.2 s) = 약 0.76 s이다. `_row_cap`은 byte 기준(stt_models.py:479-484)이라 30 s보다 짧은 chunk는 이미 4 row 이상일 … |
| ECA-06 | 언어 ID | E3 주의: frame 수가 같은 창을 feature 계산 뒤 padding 없이 쌓아 한 번에 분류한다 | A | E3 | M | 조건부+2차 | 100분 파일은 창 2-3천 x 14 ms = 28-42 s가 bucket당 batch(상한 16) 160-400회 x 15-20 ms = 3-8 s로 줄어 25-35 s 절감이라는 산식이 맞다(launch-bound라 batch당 host 시간이 거의 같다는 가정)… |
| SPK-02 | DiCoW·align | [E3, A/B 필수] DiCoW 인코더 입력을 batch의 가장 긴 창 길이로 절단 (지금은 모든 창을 30 s로 패딩해 1500프레임 전부 인코딩) | A | E3 | M | 조건부+2차 | 인코더 5.1 s(4 batch × 약 1.28 s)에서 길이 내림차순 batch의 T가 1.0 / 0.45 / 0.22 / 0.1 정도라면 선형 비용만으로 1.5-2.8 s가 줄 수 있다(창 길이 분포 미측정). 단, graph decode의 key에 인코더 길이가… |
| SML-02 | STT 모델 | batched step에서 먼저 끝난 행에 다음 prompt를 채워 넣는다 (group의 step 수가 최장 행에 묶이는 낭비 제거) | A | E3 | L | 조건부+2차 | 절약은 group의 step 수(Σ max_g 대 Σ t_i / 행 수)에서 나온다. replay 약 8.2 s(11.95 s - chunk당 0.31 s x 12)의 20 %가 상한 약 1.6 s이고, 여유 position 제약과 route 끝의 빈 행을 감안하면 … |
| VAD-06 | 미디어·VAD | [E3 주의] 창별 `lstm_cell` 반복을 block당 `torch.lstm` 한 번으로 | B | E3 | S | 조건부 | oneDNN 경로의 속도는 미측정이다. 산술(131k MAC/창)만으로 창당 약 10-25 µs가 남는다고 보면 LSTM 1.18 s -> 0.3-0.7 s(28,974창)다: meeting은 VAD 시간 -0.15-0.25 s(wall 0), 100분은 7.6 s … |
| SPK-07 | DiCoW·align | [E3, A/B 필수] DiCoW 창별 teacher-forced pass 2회(채점, 단어 시간)를 batch 단위로 묶기 | B | E3 | M | 조건부 | quick meeting 0.1-0.4 s로 본다(미측정). 4 batch 7.02 s에서 인코더 5.08-5.20 s를 뺀 1.82-1.94 s 안에 greedy generate 4회, DTW와 median 32회(large-v3에서 21.6 ms/회, 약 0.5 … |
| MED-15 | 미디어·VAD | wav_tags가 홀수 길이 LIST chunk 뒤의 pad 바이트를 건너뛰지 않음 | C | E3 | XS | 조건부 | 속도 이득은 0이다. 홀수 크기 LIST가 LIST/INFO 앞에 있는 비표준 wav에서만 tags가 바뀐다. |
| SMW-06 | STT 모델 | [E3] sampling attempt가 모두 seed 0으로 시작해 temperature 사이의 sample이 강하게 상관된다 | C | E3 | XS | 조건부 | 측정 없이는 부호를 알 수 없다. ladder가 한 단계 일찍 끝나면 decode 1회(약 1.3-1.5 s)를 벌지만 반대로 늘 수도 있고, meeting의 9.14 s 호출은 언어가 틀린 decode라 seed와 무관하게 여섯 번 모두 실패할 가능성이 크다. |
| DSP-06 | dsp·음질 | f0_track의 nfft가 2·frame_len 기준이라 파이프라인 프레임(667)에서 2048이다: 읽는 lag(<= 268)에는 1024로 충분하다 [E2] | C | E2 | S | 조건부 | FFT 길이 절반으로 블록 CPU의 30 % 안팎(약 1 s/오디오 시간, 1 thread 기준)은 타당하나 wall로는 거의 0이다: GPU 실행에서 prosody는 child 안이고, inline 실행에서도 `_whole_file_tracks`는 GIL에 묶인 v… |
| MED-16 | 미디어·VAD | 영상의 끝 trim이 audio track이 아니라 컨테이너 전체 길이를 기준으로 함 | C | E3 | S | 조건부 | 속도와 메모리 이득은 없다. 영상 입력에서 신호 끝 수십 ms와 duration_sec이 바뀌는 정확성 변경이다. |
| DIA-09 | 화자 분리 | 세 local speaker의 mask가 모두 0인 chunk는 ResNet을 돌리지 않고 상수 행으로 채운다 | C | E3 | M | 조건부 | 산술(173 ms / 16 = chunk당 10.8 ms, 무음 1분당 약 0.65 s)은 맞지만 quick suite 6개 항목에서는 0이다. 10 s 넘는 무음이 긴 녹음에서만 이득이 있어 일반 파일 기준으로는 C, 무음이 많은 긴 파일에서만 B다. |
| VQP-05 | 운율·음성품질 | [E3 주의] _walk를 run과 방향을 가로질러 lockstep으로 벡터화한다(bit 동일 불가, 가드와 스칼라 fallback 필요) | C | E3 | L | 조건부 | GPU 모드 wall 이득은 0이다(child). lockstep은 step마다 walk당 lag x 한 주기(약 60 x 130 = 7,800 원소) gather가 새로 생겨 스칼라 step(profile 33 µs, 실제 약 20 µs)과 비슷한 비용이 되므로 _… |

## 8. 검증 프로토콜: 무손실을 증명하는 절차

이 문서의 후보는 전부 "아직 구현도 측정도 안 된 제안"이다. 채택 여부는 아래 절차로만 결정한다. 2026-11-16/17 캠페인이 쓴 방식(규칙을 먼저 고정, arm 단위 A/B, 이득이 없으면 되돌림)을 그대로 잇는다.

### 8.1 등급별 증명 방법

| 등급 | 구현 전에 | 구현 후에 | 채택 기준 |
|---|---|---|---|
| E0 | 바뀌는 것이 스케줄링·재사용·I/O·컨테이너뿐인지 리뷰 | 기존 테스트 전체 + quick A/B | 출력 그룹 0건 차이, 단어 churn 0.00 %, peak 규칙 충족, 어느 항목도 느려지지 않음 |
| E1 | 옛 구현을 테스트 안에 그대로 보존 | 무작위 + 경계 입력에서 옛 구현과 `==` / `array_equal` 비교 (`tests/test_speed_equivalence.py` 방식) + quick A/B | 위와 같음. 한 건이라도 다르면 E2로 재분류하거나 폐기 |
| E2 | 차이가 들어가는 지점과, 그 값을 읽는 하류 결정(임계값, argmax, 정렬, 반올림)을 전부 나열 | rel 1e-6 비교 + 결정 뒤집힘 0건 확인 + quick A/B | 위와 같음. 가능하면 연산 순서를 지켜 E1로 다시 짜는 쪽을 우선 |
| E3 | 무엇이 바뀔 수 있는지와 기대 방향을 미리 적음(사전 등록) | quick, 통과하면 full A/B | 합격 규칙(2.3절 2번·4번) 충족 + 바뀐 출력 그룹 목록 검토. 동률이면 채택하지 않음 |

E1 동치성 테스트의 경계 입력 점검표: 빈 입력, 길이 1, 전부 같은 값, 동률(같은 겹침·같은 점수), 끝점이 맞닿은 구간, 길이가 0인 구간, NaN / inf, float 합이 순서에 민감한 조합(큰 값 + 작은 값 다수), 화자 1명 / 10명, 겹침이 전부인 구간, 단어가 없는 세그먼트, 비라틴 문자.

### 8.2 측정 규칙

- **항목**: 지금의 quick 6항목에 더해, 이번 분석이 요구하는 항목을 하니스에 추가한다(8.3절).
- **import·시작·종료가 걸린 변경**은 `ab_run.py`가 아니라 새 프로세스 CLI(`cli_wall.ps1` 방식: arm을 번갈아 3회 이상)로 잰다. `ab_run.py`는 타이머 전에 torch를 import한다.
- **잡음**: 회의 벽시계는 실행 간 약 2 s 움직인다. 2 s보다 작은 이득은 벽시계 두 번으로 판정하지 말고, 해당 구간의 타이머(`AB_WRAP`)나 호출 횟수·GC 시간처럼 직접 세는 값으로 판정한다.
- **프로파일러**: Python 3.12 cProfile은 스레드·torch decorator가 섞인 곳에서 틀린 값을 냈다. 스테이지 내부는 `perf_counter` 래핑으로, GPU 구간은 호출 끝에서 동기화한 뒤 잰다.
- **메모리**: peak RAM은 자식 프로세스의 working set을 포함해서(`ab_run.py`가 launcher의 자식까지 따라감), peak CUDA는 allocated와 reserved를 함께 기록한다. 캐시·상주를 늘리는 후보는 quick 6항목 전부에서 peak를 확인한다(항목마다 peak를 만드는 모델이 다르다).
- **열 상태**: MSI의 GPU는 냉각 설정에 따라 같은 파일이 12분 또는 4.9분 걸린 기록이 있다. A/B의 두 arm은 같은 냉각 상태에서 번갈아 돌리고, GPU 클럭·온도를 함께 남긴다.
- **한 arm에 한 가지**: 서로 독립이 아닌 변경을 한 arm에 묶지 않는다. 이득이 없으면(편차 안이면) 되돌린다. 캠페인에서 new13b / new14 / new17 / new19가 그렇게 되돌려졌다.

### 8.3 하니스에 먼저 추가해야 할 항목

이번 분석에서 드러난 **측정의 공백**이다. 아래가 없으면 6장의 여러 후보는 이득도 손실도 판정할 수 없다.

1. **긴 파일**: 30분, 60분, 100분 회의(AMI / ICSI 전체 길이). `align`의 2차 증가, `interaction`의 초선형 증가, prosody·text_metrics의 분당 비용, peak RAM의 길이 의존(전체 파일 float64 사본들), 자식 프로세스로 넘기는 바이트 수가 여기서만 보인다. 로그의 미완 실마리 1번·22번과 같다.
2. **model-free와 CPU 전용**: `configs/model_free.yaml` 실행(겹칠 STT가 없는데도 자식 프로세스를 띄우는 문제 등)과 GPU 없는 실행(Silero import가 남기는 torch 1스레드 설정의 영향).
3. **cold start**: 부팅 직후(페이지 캐시가 빈 상태)의 첫 실행. 모델 파일 읽기와 import의 stat 비용은 warm에서 보이지 않는다.
4. **한 프로세스에서 여러 파일**: 두 번째 파일부터의 시간과 peak CUDA(첫 파일의 AST / Laya / accent ECAPA가 남아 있는지), 캐시·gc freeze·seed의 재설정이 맞는지.
5. **비영어·다국어 긴 파일**: Whisper route가 지배하는 파일(ja, de, es, it), Qwen3-ASR route가 지배하는 파일(ko, zh, pt), 언어가 섞인 파일. STT 분당 시간이 13.5-42.7 s로 퍼지는 이유(로그 실마리 24번)를 chunk별 타이머로 본다.
6. **동영상 입력**: mp4 경로(Media Foundation 디코드 → mp3 인코드 → 다시 디코드)의 구간별 시간.
7. **스테이지 내부 타이머의 상시화**: `AB_WRAP`으로 걸던 타이머를 표준 목록으로 고정해, arm마다 같은 표(3.2절 형식)가 나오게 한다.

### 8.4 착수 전 사실 확인

- "검증 미완" 항목(영향 C, `dev`, `ops-env` 영역)은 분석가의 주장 그대로다. 착수 전에 인용된 줄을 열어 사실부터 확인한다.
- 검증을 통과한 항목도 정적 분석의 결론이다. 부록 A의 "확정하지 못한 것"에 해당 항목이 있으면 그 측정을 먼저 한다.
- 라이브러리 내부 동작(transformers 5.22.2, pyannote.audio 4.0.x, torch)에 기대는 후보는 MSI에 설치된 소스로 확인한다. 이번 분석은 torch가 없는 노트북에서 했다.

## 부록 A. 정적 분석으로 확정하지 못한 것과 측정 방법

**[SPK] speaker_stt (DiCoW) · align**

- ingest가 넘기는 `ctx.sample_rate`와 `ctx.audio.dtype`을 확인하지 못했다. 16 kHz float32가 아니면 SPK-09의 이중 변환이 실제 비용이다. 측정: 두 `_to_stt_rate` 호출에 타이머를 걸고 `resample_poly` 호출 수를 센다.
- `relabel_by_first_appearance`(diarization.py:193)가 시작순 리스트를 돌려주는지 확인하지 못했다. SPK-01의 `in_order` 빠른 경로가 적용되는지가 여기에 달려 있다. 측정: 실제 실행에서 `order == list(range(D))`를 기록한다.
- DiCoW 4 batch 7.02 s 중 인코더 외 약 1.8-1.9 s의 분해(batch generate, `_score` 2종, DTW/align_words)가 로그에 없다. SPK-07의 이득은 `_generate_many`, `_score`(attention 유무별), `align_words`에 타이머를 걸어 정한다.
- meeting과 긴 회의의 DiCoW 창 길이(b-a) 분포를 모른다. SPK-02의 상한은 batch별 최대 창 길이 합 / (30 s × batch 수)로 계산한다.
- `_CUDA_CACHE_SLACK` 값과, `transcribe_many` 끝의 `_trim_cuda_cache`(stt_models.py:1639)가 같은 shape의 DiCoW batch 사이마다 `empty_cache`를 일으키는지 확인하지 못했다. 일으킨다면 batch마다 재할당 비용이 든다. 측정: DiCoW 구간의 `empty_cache` 호출 수와 시간.
- aligner와 DiCoW 가중치를 동시에 올렸을 때의 peak CUDA(SPK-08의 전제)를 모른다. 측정: `_align_untimed` 중 `max_memory_allocated`와 reserved.
- 실제 비DiCoW 다화자 파일에서 겹침 없는 단어 비율, 짧은 run 수, `_cover_ratio` 호출 수를 모른다(SPK-04, SPK-06의 절대 이득). 측정: 비영어 회의 1건에 호출 카운터를 건다.
- speaker_stt.py:442-443의 `set(i.languages or []) <= langs`는 `languages`가 None인 ModelInfo에서 참이 된다(공집합은 부분집합). stt.py:2251-2257의 `_model_info`는 languages를 주지 않으므로, STT 단계가 뒤에서 채우지 않는다면 타 언어 세그먼트가 남아 있어도 그 모델 정보가 `pipeline_info.stt_models`에서 지워진다. meeting 출력 JSON의 stt_models로 확인이 필요하다(correctness 후보).
- timestamp 경로에서 `WhisperTranscript`의 avg_logprob / no_speech_prob은 fallback 판정을 통과한 시도의 값이 아니라 단어 시간 pass(timestamp 없는 토큰열, eager; stt_models.py:1680, 1686-1687)의 값이다. 의도된 동작인지 소유자 확인이 필요하다.
- `batch_windows` 4/16과 8의 비교는 R131에 미측정으로 남아 있다(batch 구성이 바뀌므로 E3).

**[STB] STT 라우팅: 모델 호출 외의 CPU·데이터 측면**

- `TARGET_SR`의 값을 직접 읽지 못했다(ingest.py:83). 16 kHz가 아니면 `_to_stt_rate`가 stt와 speaker_stt에서 파일 전체를 각각 재표본화한다. ingest.py의 상수를 확인하면 된다.
- 긴 회의의 실제 P(조각), D(diar 세그먼트), Pu(근거 없는 조각) 수와 `plan_chunks` 시간을 모른다. 100분 회의에서 `plan_chunks`에 timer를 걸고 세 수를 log로 남기면 된다.
- release 0.92 s(6회)가 `gc.collect()`와 `empty_cache()` 중 어디에 드는지 모른다. `_release` 안의 두 호출을 따로 재면 된다.
- `_language_probs` 단독 시간(STB-04의 호출당 이득)은 251 ms에서 encoder 약 220 ms를 뺀 추정이다. seed된 encoding에서 `detect_language`를 재면 된다.
- quick suite에서 catch-all 경로의 sparse 재decode나 pass-on이 없는 항목이 어느 것인지 모른다(STB-02의 적용 범위). 각 항목 출력의 STT_SPARSE_REDECODED와 BACKEND_FALLBACK warning의 route label을 세면 된다.
- 감지 뒤 감지 모델과 같은 Whisper 가중치로 가는 청크가 `_KEPT_ENCODINGS` 32개를 넘는 파일의 빈도를 모른다. 넘는 청크는 약 0.22 s의 encoder를 다시 돈다. 100분 파일에서 `_encode_many` 호출 수와 서로 다른 clip 수를 비교하면 된다.
- Granite의 `transcribe`가 `out.language`를 채우는지 읽지 않았다. 채우지 않으면 MixedChunk는 Qwen 경로에서만 나고 STB-09의 연쇄가 더 드물어진다. `GraniteSpeech.transcribe`의 반환을 확인하면 된다.
- `words_from_alignment`의 정규식 compile 시간과 `re` cache miss율을 모른다. 긴 회의에서 `_find_item`에 누적 timer를 걸면 된다.
- speaker_stt.py:495 다음 행이 `whisper_digits`를 부르는지 읽지 않았다(STB-10의 DiCoW 적용 범위). 그 행을 확인하면 된다.

**[LCP] 임계 경로 · 동시성 · 구조적 선택지**

- quick suite A/B 가 item 마다 새 프로세스인지 한 프로세스인지 확인하지 못했다. harness 의 실행 방식과 item 별 `torch.cuda.max_memory_allocated` 로 LCP-03 의 상주분이 이미 측정에 섞였는지 본다.
- DiCoW encoder 호출(4회 5.08 s) 동안 main thread 가 GIL 을 놓는 비율을 모른다. R142 에서 speaker_stt 가 8 → 11 s 가 된 원인도 registry 의 해당 줄을 읽지 못했다. GIL 을 계속 쥐는 probe thread 를 DiCoW 옆에 두고 speaker_stt 시간 변화를 잰다.
- laya 의 CUDA 상주 크기와 `laya.load` 가 device 를 받는지 모른다. load 전후 `torch.cuda.memory_allocated` 차이와 laya API 를 확인한다.
- 프로세스 종료가 1.3 s 중 얼마인지 모른다. 'wrote' 출력 시각과 프로세스 종료 시각의 차이를 fresh CLI 로 잰다.
- 긴 파일과 video 의 ingest 시간, `media.decode` 의 GIL 점유를 모른다. 60분 wav 와 mp4 로 ingest stage 시간을 재고, import thread 를 옆에 둔 경우와 비교한다.
- audio_quality 의 `hum_detected_hz` 와 prosody fallback 의 `dsp.hum_frequency_hz(x, sr)` 가 같은 값인지 확인하지 못했다(audio_quality.py:175 이후를 읽지 않았다). 두 경로의 값을 단위 테스트로 비교한다.
- Granite 의 row 수(ROW_BUDGET)가 실행 시점의 여유 VRAM 에 따라 달라지는지 모른다. 달라진다면 상주 모델이 남은 둘째 run 의 출력이 바뀔 수 있다. stt_models 의 budget 계산을 확인한다.
- R4 의 front −3 s 가 processing 에서는 −0.7 s 로만 나타난 이유가 registry 에 없다. sampler 없이 STT 시작 시각과 첫 Whisper load 의 끝 시각을 new15 와 new18c 에서 직접 비교한다.
- Silero import 가 남기는 `torch.set_num_threads(1)` (R41)이 CPU-only 모드의 STT 시간에 주는 영향은 측정된 적이 없다. thread 수를 바꾸면 E3 이므로 시간과 출력 차이를 함께 재야 한다.
- 긴 파일에서 front 의 peak RAM 이 STT 구간의 peak 보다 낮은지 모른다. LCP-06 적용 전에 60분, 100분 파일의 RSS 시계열을 잰다.

**[STA] STT 라우팅: 제어 흐름과 모델 호출 회계**

- 회의의 9.14 s 대안 언어 decode에서 시도별 토큰 수, avg_logprob, 압축비, 소요 시간은 얼마인가? `_finish`의 `attempt`에 기록을 넣어 한 번 실행하면 STA-01의 절감이 정해진다.
- 항목별 catch-all chunk의 길이 분포와 catch-all route의 sparse 재디코드 발생 빈도는 얼마인가? `_run_routes`에서 route별 chunk 구간을 기록하면 STA-03의 적용 범위가 정해진다.
- pyannote 실행 중의 peak CUDA(활성 메모리)는 얼마이고 `_dtypelock`은 pyannote 추론을 보호하는가? `torch.cuda.max_memory_allocated`를 diarization 앞뒤로 재고 `_dtypelock.py`를 읽으면 STA-02의 가부가 정해진다.
- 실행의 peak RAM은 어느 시점(검출 구간인지 LLM load 구간인지)에 생기는가? 단계별 RSS를 기록하면 STA-05의 일시 한도를 정할 수 있다.
- 60분과 100분 회의의 P(piece 수), D(diarization segment 수), 자기 창이 없는 piece 수는 얼마인가? `plan_chunks`에 타이머와 개수 기록을 넣으면 STA-04, STA-07, STA-11의 실제 크기가 나온다.
- release 0.92 s(6회)는 `gc.collect`와 `empty_cache`에 어떻게 나뉘고 여섯 번째 호출은 어디인가? 코드에서 세어지는 것은 idle Whisper, Granite, Qwen3-ASR, Whisper, aligner의 5회이다. `_release`와 `_align_untimed`의 release에 타이머를 나눠 걸어야 한다.
- ingest가 주는 `ctx.sample_rate`는 16000인가? 아니라면 `_to_stt_rate`가 전체 파일에 두 번 도는 시간을 재야 한다(STA-12).
- `strip_whisper_fillers`와 `whisper_digits`(stt_models.py:1039-1090, 읽지 못함)는 `avg_logprob`를 그대로 넘기고 text를 단어 없이 정리할 수 있는가? STA-01과 STA-09의 전제이다.
- 실행 환경이 PYTHONHASHSEED를 고정하는가? 고정하지 않는다면 `combine_opinions`의 결과가 process마다 마지막 비트에서 달라지는지 두 process로 확인할 수 있다(STA-13).
- JSON의 warnings는 방출 순서 그대로인가? assemble이 정렬한다면 STA-03의 경고 버퍼링은 필요 없다.
- prior_art.md 4.3절(orchestration, R27-R44) 본문은 읽지 못했다. pyannote 실행 구간에 Whisper 가중치를 미리 올리는 시도가 거기 기록되어 있는지 확인이 필요하다(5절 목록에는 없다).

**[SMW] STT 모델: Whisper 계열 (Whisper large-v3 · DiCoW)**

- transformers 5.22.2의 `WhisperTimeStampLogitsProcessor.__call__`이 아직 행별 Python loop인지 확인하지 못했다(.venv 접근 금지). MSI에서 소스를 읽고 DiCoW batch의 step당 processor 시간을 timer로 잰다 (SMW-03의 전제).
- cross-attention K/V projection(GEMM 64개, [1500x1280]·[1280x1280] fp16)의 실제 시간을 모른다. `torch.cuda.synchronize`로 감싼 micro-bench로 잰다 (SMW-01, SMW-02의 이득 근거).
- 연속 buffer의 K/V와 transpose view의 K/V가 CUDA fp16 eager attention에서 bit 동일한 결과를 내는지 모른다. 16 clip에서 `WhisperScore`를 bit 비교한다.
- fleurs_ja와 mix_de의 peak CUDA가 어느 구간(encoder 순간 할당, beam step, sampling step 공존)에서 나오는지 모른다. 구간마다 `reset_peak_memory_stats`를 넣어 잰다.
- beam search에서 `beam_idx`가 항등 순열인 step의 비율을 모른다. `reorder`에 counter를 넣어 16 clip에서 센다 (SMW-12).
- fallback ladder의 깊이 분포와 1행 sampling step의 시간을 모른다. `decode_with_fallback`에 attempt 수 로그를 넣어 quick suite와 FLEURS ta_in에서 센다. meeting의 9.14 s 호출에서 attempt별 token 수와 시간도 함께 본다.
- transformers의 Whisper generate가 호출마다 쓰는 고정 Python 비용(config 복사, init token, processor 구성)을 모른다. `max_new_tokens=1`인 generate의 시간으로 잰다. opt-ctx-gen-n6은 generate 14.6 s 중 6.3 s가 Python에서 보인다고만 기록한다.
- `transcribe_many` 끝의 `_trim_cuda_cache`(1639)가 DiCoW batch 사이에서 실제로 `empty_cache`를 일으키는지, 그 뒤 재할당 비용이 얼마인지 모른다. 호출과 다음 batch의 첫 할당을 timer로 잰다.
- `Stt._release`와 `SpeakerStt`의 `gc.collect()`(stt.py:866, speaker_stt.py:435)가 Whisper wrapper 해제에 필요한지 모른다. `del` 직후 gc 없이 `torch.cuda.memory_allocated`가 내려가는지 본다. 내려가면 release 0.92 s 중 gc 몫을 줄일 여지가 있다 (stt.py unit 소관).
- DiCoW에서 단어가 timing되면 `best`가 timing pass의 결과로 바뀐다(1679-1680). 그래서 출력의 avg_logprob은 `<|notimestamps|>` 열의 값이고 fallback 판정은 timestamp 열의 값이다. 의도한 정의인지 소유자 확인이 필요하다 (출력 필드의 의미 문제, 속도와 무관).
- DiCoW의 `_score` 호출당 시간(score pass와 timing pass 각각)이 기록에 없다. 83회 1.73 s를 Whisper와 DiCoW로 나눠 잰다 (SMW-10의 이득 근거).
- Whisper route의 chunk loop(stt.py:574 이하)를 다 읽지 못했다. 다음 chunk를 아는 지점과 `state.encodings` 조회 순서를 확인한 뒤 SMW-11의 호출 위치를 정한다.

**[VAD] VAD**

- rescan의 실제 비중: 항목별 구간 수, 길이 분포, `_rescan_gaps` wall. `_silero_spans`(1차)와 `_rescan_gaps`에 timer를 두고 quick suite 6개 항목에서 잰다.
- `batched()` 첫 호출의 wall과 그 안의 `audio_forward` 첫 실행 몫: fresh process에서 timer로 잰다.
- `_steps`의 창당 40.7 µs의 분해(addmm 2회 대 dispatch, interpreter): `torch.profiler`로 `_steps` 한 block을 잰다.
- 이 torch 빌드에서 CPU `torch.lstm`이 oneDNN을 쓰는지, 그 결과가 `_steps`와 비트 동일인지: MSI에서 corpus 전체로 `torch.equal`을 확인한다.
- block 전체 addmm([m,128])의 행이 [1,128] addmm과 비트 동일인지(MSI의 BLAS): 임의 행렬 10만 행으로 확인한다.
- GIL 경합 아래 block당 재획득 대기 횟수: GIL을 쥔 스레드 옆에서 `_steps` 반환과 다음 호출 사이의 간격을 block마다 기록한다.
- silero-vad 6.2.3의 span padding이 512의 배수 ± 480인지(.venv를 읽지 않아 가정으로 두었다): debug 실행에서 rescan 구간 시작의 `a % 512`를 찍는다.
- `import silero_vad`가 torchaudio 등 추가 모듈을 끌어오는지와 그 시간: MSI에서 `python -X importtime`으로 잰다.
- 긴 압축 파일(60분, 100분 mp3)의 ingest decode 시간과 mono에서 `media.downmix`가 표본을 그대로 넘기는지: media.py 439행 이하를 읽고 timer로 잰다.
- bench/run_asr.py:280의 `Vad()`가 프로세스당 한 번인지 세션마다인지: 해당 함수의 호출 구조를 확인한다.
- new20에서 60-100분 파일의 vad stage 시간: 긴 파일 A/B가 없다(R152).
- model-free 모드에서 audio_quality가 `frame_rms_db`와 같은 frame 수준 track을 따로 계산하는지: audio_quality.py를 읽어 확인한다.

**[SML] STT 모델: 음성 LLM (Granite · Qwen3-ASR) · 정렬기 · 로더**

- aligner forward가 19-657 id에서 79-108 ms로 거의 고정인 이유를 코드로 확정하지 못했다. 측정: torch.profiler(record_shapes)로 1 s와 28 s clip의 kernel launch 수, self CPU 대 CUDA 시간, audio tower 대 LM 시간을 나눈다. 1 s clip의 `input_features` shape과 `use_cache=False` 전달 가능 여부도 확인한다. launch-bound(두 tower의 eager 실행)라면 R120의 '8개 batch에서도 고정 비용이 남는다'는 관찰과 맞지 않으므로 batch forward 한 번의 시간도 함께 잰다.
- 영어 회의에서 DiCoW가 first-pass 단어를 대체할 때 aligner가 만든 단어 시간(21회 2.08 s + load 1.38 s)이 speaker_stt의 매칭, gating, hybrid에서 실제로 읽히는지 확인하지 못했다. 읽히지 않는다면 그 구간 3.68 s는 버려지는 계산이다. 확인: speaker_stt.py에서 first-pass `SttWord.start_sec/end_sec`의 사용처를 추적한다.
- 기본 routing이 aligner 비대상 언어(ar, hi, th, vi 등 19개)를 Qwen3-ASR로 보내는지 모른다(SML-04의 적용 범위). 확인: `resolve_routes`의 기본 route별 languages와 그런 언어 파일의 `state.untimed` 내용.
- peak CUDA 수치가 max_memory_allocated인지 reserved인지, Granite 구간의 peak가 정확히 '3행 step + 한 prompt prefill' 순간인지 모른다. 측정: Granite `transcribe_many` 안에서 group별 `max_memory_allocated`와 `memory_reserved`를 기록한다.
- chunk별 생성 token 수의 분포(SML-01의 G 초과 빈도, SML-02의 낭비율)를 모른다. 측정: quick suite와 긴 회의의 `LlmTranscript.n_tokens`를 group 순서대로 덤프해 Σ rows x max 대 Σ t와 `n_tokens >= 192/256` 비율을 계산한다(GPU 불필요).
- run당 `_GraphStep` capture 횟수와 1회 시간(1행, 3행)을 모른다. 측정: `_GraphStep.__init__`에 perf_counter 로그.
- `Stt._release` 0.92 s의 gc.collect 대 empty_cache 비율과, 모델이 refcount만으로 풀리는지(accelerate hook 등 순환 유무)를 모른다. 측정: `del` 직후와 gc 직후의 `memory_allocated`, 두 호출의 시간.
- transformers 5.22.2가 `_Slice[...]`의 tensor를 복사 없이 parameter storage로 쓰는지(SML-06의 data_ptr 대응)와 loading thread가 load마다 새로 생기는지를 모른다. 측정: load 직후 parameter와 `_read` 반환 tensor의 data_ptr 일치율, thread id 집합.
- Qwen3-ASR decode 1회 2.0 s(약 89 token)의 prefill 대 replay 비율을 모른다. 측정: `decode` 안에서 generate(1 token)와 replay 루프를 따로 timer로 잰다.
- transformers 5.22.2의 StaticCache를 forward 없이 초기화할 수 있는지(SML-08) 확인하지 못했다(.venv를 읽지 않음). 확인: `StaticCache`/`StaticLayer`의 초기화 메서드.

**[LGP] 모델 수명 주기와 VRAM 타임라인**

- release 0.92 s / 6회의 내역(dict 삭제, gc.collect, empty_cache)과 6회가 어느 호출인지: `Stt._release`, aligner inline release, speaker_stt release에 perf_counter를 세 구간으로 나눠 넣어 잰다.
- `torch.cuda.empty_cache()`가 GIL을 놓는지: torch/csrc/cuda/Module.cpp를 확인하거나, 다른 thread의 Python loop 진행량을 empty_cache 도중에 잰다 (LGP-11의 전제).
- Laya 모델의 CUDA 점유량과 dtype: `laya.load` 전후 `torch.cuda.memory_allocated()` 차이 (LGP-01, LGP-14의 임계).
- pyannote와 LID ECAPA의 allocated 크기: STT 시작 시점 `memory_allocated`. reserved 134 MB 중 graph pool keeper와 cuBLAS workspace 몫을 가른다 (LGP-02).
- 피크 RAM(meeting 5289 MB)이 생기는 시점: RSS sampler로 확인한다. tail이라면 마지막 `_fastload` 뒤 pinned 128 MB 해제와 Laya의 CPU 선로드가 후보가 된다.
- detection Whisper 첫 load 1.99 s와 두 번째 1.22 s의 차 0.77 s 내역: 첫 load 안에서 처음 import되는 모듈과 첫 사용 비용을 타이머로 나누고 `Stt.prefetch` thread로 옮길 수 있는 부분을 가린다.
- `_align_untimed`가 untimed가 0개이거나 aligner 미지원 언어뿐일 때도 aligner를 로드하는지: stt.py 1160행 이전을 읽지 못했다. 로드한다면 1.38 s + release를 건너뛸 수 있다.
- detection이 없는 run에서 pyannote 캐시(reserved 약 1.9 GB)가 첫 STT load까지 남을 때의 피크 reserved: 그런 파일로 `max_memory_reserved`를 잰다. Whisper load는 2092 -> 3192로 잘 재사용되었다.
- CLI 종료 비용: `gc.unfreeze()`(runner.py:314-315) 뒤 interpreter finalization의 전체 수집과 CUDA teardown 시간. JSON 기록 뒤 프로세스 종료까지를 재고 빠른 종료 가능성을 본다 (CLI 진입 파일 미열람).
- ingest의 `TARGET_SR` 값: 16 kHz가 아니면 vad.py:119, language_id.py:163, stt.py:2265, speaker_stt.py:464가 각각 전체 파일을 `resample_poly`하므로 공유 cache 대상이 된다.
- fbank 0.36-0.39 s가 GPU가 노는 host launch 시간인지: torch.profiler로 fbank 구간의 GPU busy를 본다 (LGP-09의 이득 상한).
- 한 프로세스에서 여러 회의를 도는 경로(bench 스크립트, 라이브러리 사용)가 실제로 있는지와 그때의 두 번째 run 피크 CUDA (LGP-01의 적용 범위).
- silero_vad 6.2.3의 import가 실제로 `torch.set_num_threads(1)`을 부르는지: import 전후 `torch.get_num_threads()`를 출력한다 (registry R41 근거, 직접 미확인).

**[DIA] 화자 분리**

- pyannote.audio 4.0.x와 lightning의 소스를 이 세션에서 읽지 못했다(.venv 밖 분석, 노트북에 torch 없음). DIA-01, 02, 07, 08, 09의 내부 구조 서술은 가정이다. MSI에서 해당 소스 파일을 확인해야 한다.
- R29의 realpath 0.38 s가 `inspect.stack` 안의 `inspect.getmodule`(sys.modules 전체에 realpath)에서 오는지 huggingface_hub 캐시 해석에서 오는지: pyannote load를 cProfile로 돌려 `realpath`와 `inspect.stack`의 callers를 본다.
- pyannote VBx의 AHC 초기화가 `scipy linkage(centroid)`라면 활성 embedding 수 E에 대해 시간과 메모리가 O(E^2)이다. 100분 회의(E 9-15천 추정)에서 clustering 구간의 시간과 peak RAM을 재야 한다(pdist만 0.3-0.9 GB일 수 있다). 최적화된 arm은 5분보다 긴 회의에서 측정된 적이 없다.
- fbank 0.36-0.39 s(22 호출)가 연산량에 비례하는지 launch 구속인지: fbank 앞뒤에 `torch.cuda.synchronize`를 둔 timer로 16 chunk 입력과 25 s 단일 입력을 비교한다. '22 호출'이 18 batch 외에 어디서 오는지도 확인한다.
- `pipeline.embedding_batch_size`의 실제 값(R61은 16 chunk, R57은 32로 적음)과 batch 크기별 chunk당 시간 및 diarization 구간의 CUDA peak: 값을 출력하고 8/16/24/32를 재면 된다. 크기를 바꾸면 GEMM 행 수가 달라져 E2/E3다.
- zero-weight 화자 행의 embedding이 상수인지 NaN인지, 같은 batch 안에서 행마다 비트가 같은지(DIA-09의 전제): 실제 ResNet 출력에서 mask 합이 0인 행들을 `array_equal`로 비교한다.
- pyannote 4.0.7의 `get_embeddings`가 `Audio.crop`에 `duration=`을 넘기는지: port(403)는 넘기지 않는다. 모든 chunk의 표본 수가 같은지와 원 loop와 crop 결과가 같은지를 실제 파일에서 확인한다(지금의 단위 test는 가짜 pipeline이다).
- pyannote 실행 뒤 TF32가 프로세스 전체에서 꺼진 채 남는다. 뒤의 fp32 CUDA 단계(AST, ECAPA accent, Laya 등)가 그 때문에 얼마나 느린지는 단계별 timer를 TF32 on/off로 재면 알 수 있다. 되돌리면 출력이 바뀌는 E3이라 A/B가 필요하다.
- MSI의 numpy 버전과 BLAS(OpenBLAS kernel 종류): DIA-05와 DIA-11의 bit-identical 여부(FFT의 행 독립성, GEMM의 행 위치 의존)가 여기에 달려 있다. `np.show_config()`와 동등성 test로 확인한다.
- model-free 모드의 peak RAM 기준값(DIA-05의 block 크기를 +10 % 한도에 맞추기 위해): model-free 20분과 60분 run의 peak RSS를 잰다.
- `Context.overlap_spans()`와 `speaker_spans(exclude_overlap=True)`의 run당 호출 수(prosody, text_metrics 쪽): 호출 counter를 넣어 재면 DIA-03의 화자별 캐시 이득이 정해진다.
- pyannote 가중치와 cuDNN 버퍼가 STT 동안 실제로 차지하는 CUDA 양(DIA-15): diarization 직후와 pipeline을 CPU로 내린 뒤의 `torch.cuda.memory_allocated` / `memory_reserved`를 비교한다.

**[ECA] ECAPA · 언어 식별**

- pyannote import thread가 lid 구간에서 순수 GIL-bound인가(lid의 +2.1 s가 그대로 import 지연인가): language_id backend를 none으로 둔 run과 지금 run의 pyannote ready 시각을 cli_wall로 비교한다.
- 창당 14 ms 중 shape별 준비(cuFFT plan 생성, cuDNN algorithm 조회)의 몫: 같은 프로세스에서 같은 창들을 두 번 돌려 1회차와 2회차를 비교하고 `torch.backends.cuda.cufft_plan_cache.size`를 읽는다.
- cuFFT plan이 쥔 실제 VRAM: lid 뒤 `cufft_plan_cache.clear()` 전후의 nvidia-smi memory.used를 비교한다.
- frame 수가 같은 창의 B=1 대 B=k 결과가 MSI CUDA(TF32 off)에서 bit 동일한가: 행별 `torch.equal` 개수를 센다.
- `torch.jit.trace`가 이 포트를 길이 일반 그래프로 만드는가(TracerWarning 유무)와 trace 시간, 그리고 `torch.jit.optimized_execution(False)`가 torch 2.14에서 thread 범위인가.
- 두 snapshot의 hyperparams(std_norm, channels, n_mels): launch 집계와 메모리 수치의 전제다. MSI의 D:\aa-models\hub에서 확인한다.
- 억양 단계의 시간(load 0.27 s 외 화자당 분류 시간): `_accent`에 타이머를 넣어 tail에서의 몫을 잰다.
- run 경로에서 torch 기본 CPU generator를 seed 없이 읽는 곳이 있는가(ECA-09의 전제): `torch.rand`, `randn`, `multinomial`, `randperm`을 Grep하고 A/B로 출력을 비교한다.
- `_dtypelock`이 ECAPA 생성을 덮는가, 억양 load 시점에 sentiment preload thread가 transformers 모델 생성 중일 수 있는가(ECA-12의 실제 발생 여부).
- `ctx.sample_rate`가 항상 16 kHz인가: 아니면 language_id.py:160-164가 파일 전체를 매 run 재표본화하고, 억양 쪽은 창별로 따로 재표본화한다.
- `ctx.language_windows`의 소비부(stt.py:535 이후)가 조각마다 창 전체를 선형으로 훑는가: 그렇다면 O(조각 수·L)이다. STT 단위에서 확인이 필요하다.
- CPU-only 모드에서 Silero import가 남긴 `set_num_threads(1)`(open lead 20) 때문에 ECAPA가 단일 thread로 도는가: CPU 모드의 lid 단계 초를 thread 수별로 잰다(값이 바뀌면 E3).
- 억양 경로의 zero-padding batch(text_metrics.py:894-904)와 fine-tune 평가의 무padding batch(ecapa_finetune.py:268)가 다르다: 10 s 미만의 나머지 창이 padding의 영향을 받는데 calibration이 어느 조건에서 맞춰졌는지 확인한다(변경은 E3라 정확도 A/B가 필요하다).
- ECA-02에서 lid kernel이 ResNet batch 뒤에 쌓일 때 CUDA launch가 host를 막는지: 두 thread를 흉내 낸 micro-bench로 확인한다.

**[TXM] text_metrics**

- arm new20에서 quick meeting의 text_metrics가 1.15 s(R147)인지 3.75 s(과제의 타이머 목록, laya 로드 2.6 s 포함)인지 확정하지 못했다. `_run`에 accent 로드 / ECAPA forward / laya 대기 / 첫 predict / 텍스트 계산 타이머를 넣어 분해하면 된다.
- `_prolongations`의 실제 비용: 60-100분 단일 화자 파일(en, ja, zh)에서 화자당 타이밍된 단어 수와 길이 그룹 크기, 함수 시간을 잰다. ja/zh에서 STT 단어의 단위(1-2자인지)가 추정치를 좌우한다.
- 계수기 없는 언어(nl, ru, hi 등)의 활발한 회의에서 overlap 구간 수 V와 조각 수 P, `_syllable_rates` 시간을 잰다.
- laya 첫 predict 0.29 s의 구성(토크나이저 첫 사용, CUDA 지연 초기화, 지연 import)을 프로파일해 GIL을 쥐는 몫을 알아야 TXM-05의 이득을 판단할 수 있다.
- ECAPA accent forward의 batch(4 × 10 s)당 시간과 화자당 실제 창 수를 MSI에서 잰다.
- `stages/__init__.py:32`의 `TextMetrics()` 인스턴스가 한 프로세스의 여러 파일에 재사용되는지 확인하지 못했다. 재사용된다면 `_accent_cache`(가중치 약 83 MB)와 laya `_AGENTS`가 다음 파일의 STT 구간(CUDA 여유 90-171 MB)에도 GPU에 남고, `_accent_calibrated`에는 이전 파일의 화자 키가 남는다(지금은 label 조건 때문에 결과에 영향이 없다). 한 프로세스에서 두 번째 파일의 피크 CUDA를 재면 된다.
- tokenize.py import 시간과 prosody 자식 프로세스가 이를 import하는지를 `python -X importtime`으로 확인한다.
- laya `predict_batch`의 결과가 batch 구성에 의존하는지(화자 통합 호출이 E1이 될 수 있는지)는 .venv 밖에서 확인할 수 없었다. 같은 발화를 단독과 묶음으로 넣어 확률을 비교하면 된다.

**[DSP] dsp · audio_quality**

- `_true_peak_gain_bound(4)`의 실제 값과, 실제 녹음에서 2 s 블록 / 64 ms sub-window가 처리되는 비율: LevelMeter에 counter를 넣어 EN2002b-5m과 48 kHz stereo 파일에서 센다 (DSP-03의 이득을 결정).
- `media._open_audio`가 내는 블록 크기(push 횟수): 작으면 push당 고정 비용(sosfilt 호출, 채널별 bool_runs)이 커진다. decode 루프에서 블록 길이 분포와 `meter.push` 누적 시간을 잰다.
- MSI의 numpy 버전에서 `np.nanmedian(axis=1)`이 `_nanmedian_small`(masked median + all-NaN slice별 warn)을 타는지, 실제 파일의 all-NaN 창 수와 `_nan_median_filter` 시간 (DSP-07).
- 실제 파일에서 `rms < energy_gate`인 프레임 비율 g (DSP-05): prosody에서 `(filtered < floor + 10).mean()`을 quick suite 6개 항목에 대해 기록한다.
- 긴 파일(60-100분)에서 프로세스 peak RAM이 audio_quality / prosody 구간에서 정해지는지: 단계별 peak working set을 model-free와 GPU 모드에서 잰다 (DSP-01, 02, 04의 impact 등급을 결정).
- prosody의 `INTENSITY_FRAME_SEC`와 `cfg.frame_sec`가 audio_quality의 0.025 / 0.01과 같은지: 같다면 prosody.py:217의 intensity track은 audio_quality의 `rms_db`와 bit 동일이라 2.9 MB(60분) track을 넘겨 rms_db_track 2회를 없앨 수 있다. 이번 범위에서 값을 읽지 못했다.
- pypocketfft의 행 묶음(SIMD 폭)과 scalar 나머지 처리: 행 분할(8의 배수)이 bit 동일한지 `array_equal` test로 확인한다 (DSP-01).
- f0 블록 크기 64 / 128 / 256 / 512 × thread 1 / 4의 시간표(프레임 667, nfft 2048)와 nfft 1024 변형의 시간 및 출력 차이 (DSP-06, DSP-10).
- scipy의 upfirdn과 sosfilt가 GIL을 놓는지: 놓는다면 ingest에서 meter를 decode 옆 worker thread로 옮길 여지가 있다. thread 2개로 동시 실행 시간을 재면 알 수 있다.
- audio_quality가 front의 pyannote import 대기(약 4 s) 안에 완전히 들어가는 파일 길이의 상한: 길이별 front 타이머로 audio_quality가 임계 경로가 되는 지점을 찾는다.

**[RUN] 러너 · Context · 설정 · CLI · assemble · 스키마**

- 긴 파일(30분, 100분)에서 전방의 단계별 시간(VAD, audio_quality, language_id, diarization 실행)과 pyannote load 완료 시각을 모른다. opt-base-full을 timer와 함께 돌려 임계 경로가 main으로 뒤집히는 길이를 잰다 (RUN-01의 임계값)
- STT 시작 전 구간의 세대별 GC 시간을 모른다(gen2 0.43-0.59 s는 R42와 R35의 차이로 유도한 값이다). gc.callbacks로 구간별(CLI import, torch import, 전방), 세대별 시간을 잰다
- 자식 프로세스가 실제로 언제 끝나는지, 부모의 RAM peak가 자식 계산 구간과 겹치는지 모른다. 부모와 자식 RSS를 100 ms 간격으로 같이 샘플링한다 (RUN-03, RUN-08)
- R34의 'true peak RAM'이 같은 시각의 합인지 각 peak의 합인지 기록만으로는 알 수 없다. 측정 스크립트를 확인한다
- 프로세스 종료 구간(출력 기록 -> 프로세스 끝)의 길이를 모른다. PowerShell Measure-Command wall에서 processing_time_sec와 import 시간을 빼서 잰다 (RUN-06)
- 자기 모듈 import 1.7-1.98 s의 모듈별 분해를 모른다(numpy와 scipy 포함 여부, 단계 모듈과 text.*의 몫, typer / rich / pydantic / schema / config의 몫). MSI에서 python -X importtime으로 부모와 자식 각각 잰다 (RUN-07, RUN-12, RUN-13)
- 설치된 typer 버전이 rich를 즉시 import하는지 모른다(.venv는 보지 않았다). importtime 출력으로 확인한다
- quick suite가 항목마다 fresh process인지 한 프로세스인지 기록만으로는 확정하지 못했다. suite 실행 스크립트를 확인한다 (RUN-04의 이득 계산)
- miniaudio decode와 resample_poly가 GIL을 얼마나 놓는지 모른다. ingest를 import thread 옆에서 돌려 ingest 시간과 front timer를 잰다 (RUN-05)
- pyannote 실행의 CPU 연산(fbank, clustering)이 torch thread 수(Silero import가 1로 바꿈)에 따라 bit 단위로 달라지는지 모른다. thread 수 1과 기본값에서 diar_segments와 임베딩 hash를 비교한다 (RUN-01의 전제 2)
- _pkgmap.install()과 _tfimport.install()이 자식 프로세스에서 치르는 비용을 모른다(transformers를 쓰지 않는 자식에서는 불필요할 수 있다). 자식의 importtime으로 잰다

**[LDI] 프로세스 시작 · import · 로딩 인프라**

- MSI의 RAM 크기와 weight 약 16 GB가 page cache에 함께 남는지, `_fastload` 경로의 cold load 시간(구 경로의 Whisper 9.06 s만 기록됨): standby list를 비운 뒤 모델별 load를 perf_counter로 잰다 (LDI-05의 전제).
- CLI의 시작/종료 1.3 s [R11]가 시작과 종료에 어떻게 나뉘는지: `analyze` 반환 시각, atexit 첫 handler 시각, 외부에서 본 프로세스 종료 시각을 기록한다 (LDI-06).
- STT 시작 이전의 GC 시간을 세대별, thread별로: gc.callbacks에 timer를 달아 front 구간만 집계한다 (LDI-03의 이득 크기).
- pyannote load의 `inspect.stack` 2회(0.58 s, profiler)와 `realpath` 0.38 s [R29]의 호출 위치와, `context=0`으로 충분한지: .venv의 lightning/pyannote 코드를 읽어야 하며 이번 범위 밖이었다. 그 thread가 front의 임계 경로이므로 절단되면 약 0.4 s까지 front에 반영된다.
- transformers가 load마다 regex 1,264개를 compile하는 코드와 load 간에 패턴이 달라지는 이유 [R20, R26]: .venv의 core_model_loading을 읽고 load 2회의 패턴 집합을 비교한다.
- laya 모델의 GPU 상주 크기와 agent를 CPU로 내리는 API의 유무, AST 모델이 audio_events 뒤 해제되는지: `torch.cuda.memory_allocated`를 stage 경계마다 읽는다 (LDI-02).
- AST load(1.90-2.05 s 대 단독 0.2 s)가 `_dtypelock.LOCK`을 기다리는 시간과 GIL을 기다리는 시간의 분할: `holding()` 진입 대기를 timer로 잰다. laya의 `build_model` 전체가 lock 안에 있다 (sentiment.py:248).
- 설치된 typer 버전에서 `import typer`가 rich를 즉시 import하는지와 그 시간: `-X importtime`으로 cli 모듈만 잰다.
- 한 실행에서 `importlib.metadata.version`/`distribution`이 불리는 횟수와 시간(transformers, lightning, torchmetrics의 버전 검사): 호출을 감싸 세고 잰다. 크면 `_pkgmap`과 같은 key로 cache할 수 있다.
- Windows Defender 실시간 검사가 DLL load, .pyc 읽기, weight 읽기에 더하는 시간: venv와 모델 폴더를 제외했을 때의 `-X importtime`과 load 시간 비교 (사용자 설정이므로 보고만 한다).
- Tailscale SSH 연결 1회와 원격 `powershell -NoProfile` 기동 1회의 시간: `Measure-Command { ssh msi exit }` (LDI-11의 이득 크기).
- Whisper wrapper가 processor/tokenizer의 상태를 바꾸는 호출(`set_prefix_tokens` 등)을 하는지: stt_models.py의 Whisper class 전체를 확인해야 한다 (LDI-10의 전제; 이번에 읽은 범위는 load 부분뿐이다).
- model-free 실행(2/20/60분)의 wall이 child 유무로 얼마나 다른지: laptop profile은 stage 시간만 있고 child 기동을 포함한 wall이 없다 (LDI-04).
- `torch.cuda` context와 cuDNN DLL의 초회 초기화가 front의 어느 stage(LID로 추정)에서 얼마나 걸리는지: 첫 CUDA 연산 앞뒤를 timer로 잰다. GIL을 놓는 구간이면 torch import 직후 thread로 앞당길 수 있다.

**[VQP] 음성 품질 · 운율 · 자식 프로세스**

- model-free 60 s 이상 실행에서 child의 순손실 크기: MSI에서 model-free 2분, 20분 wall을 `_IN_CHILD` on/off로 잰다(VQP-01).
- 'true peak RAM'(R34의 +321 MB)이 동시 합인지 프로세스별 peak의 합인지, 부모 peak가 child 종료 전인지 후인지: Job 단위 PeakJobMemoryUsed와 시각별 working set을 기록한다(VQP-02).
- child import 1.75 s의 내역(scipy.signal, pydantic schema, stage 13개와 text/media 모듈): `python -X importtime`으로 `audioanalizer.pipeline.stages.prosody` import를 잰다(VQP-06).
- `windows @ _SINC_W.T`가 MSI의 BLAS에서 행 수와 무관하게 행별로 같은 bit인지: 행별 호출과 일괄 호출을 `array_equal`로 비교한다(VQP-04, VQP-09).
- numpy가 비연속 2-D view의 axis=1 평균을 연속 복사본과 같은 bit로 내는지: `_periodicity` 동치 테스트로 확인한다(VQP-11).
- 실제 발화에서 `_walk`, `add_chain`, `_formants`의 MSI 몫: child에서 cProfile(스레드 포함)로 EN2002b-5m과 60분 회의를 잰다. laptop profile은 합성음(전부 유성)에 프로파일러 과대가 섞여 있고 `analyze_voice` 누적(23.5 s)이 하위 합(약 42 s)과 맞지 않는다.
- 100분 파일(float32 384 MB)의 pipe 전송 시간과 child의 peak working set: `_send` 구간과 child 프로세스를 잰다.
- `BURG_BATCH_ROWS`를 64, 128, 256으로 바꿨을 때의 시간(행별 연산이라 값은 같을 것으로 기대): 30 s 연속 발성에서 `_burg_lpc`만 잰다.
- config에서 model-free STT를 가리키는 필드명과 값(VQP-01 조건식), audio_quality stage가 읽는 context 필드 목록(VQP-10): 해당 파일을 확인한다.
- 설치된 scipy 버전에서 `resample_poly`가 배열 `window`를 받는 경로가 기본 설계와 같은 계수를 주는지(VQP-16): 기본 호출과 비교하는 테스트로 고정한다.

**[LXS] 스테이지 간 중복 계산**

- Whisper encoder가 같은 클립에 대해 반복 실행되는지 확인하지 못했다(대체 언어 decode, temperature 재시도, 검출 → 같은 모델의 전사). stt_models.py:1761 `_encode`, 1800 `_encode_many`, 1867·1950의 `encoder_outputs` 전달만 봤다. 측정: `_encode` 호출 수와 (클립 시작, 끝, 모델) 고유 키 수를 quick meeting에서 세고 encoder 한 번의 시간을 잰다. 반복이 있으면 같은 가중치·같은 입력의 E1 재사용 후보다.
- prosody의 `f0_win = max(0.025, 2.5 / cfg.f0_min_hz)`가 0.025가 되는 설정(f0_min_hz >= 100)인지 확인하지 못했다. 그 경우 hum이 없을 때 prosody.py:203-205의 `level`은 audio_quality.py:150의 `rms_db`와 같은 값이다. 확인: config.py의 prosody.f0_min_hz 기본값.
- diarization 이후 `ctx.diar_segments`를 제자리에서 바꾸는 코드가 있는지(LXS-06 캐시 키, LXS-01 인덱스). 확인: src에서 `diar_segments\s*=|diar_segments\.(append|extend|sort|insert|pop|remove|clear)`와 DiarSegment 필드 대입을 grep한다. 아울러 diarization.py:484의 정렬이 반환 순서를 정하는지도 확인한다.
- 100분 파일에서 런의 peak RAM을 정하는 단계가 어디인지. audio_quality는 부모에서 x + x_lvl + 패딩으로 약 2.3 GB를 잡는다(LXS-02). 측정: MSI에서 단계별 RSS 표본, 자식 프로세스 RSS는 따로.
- 실제 긴 회의의 D와 W, 그리고 DiCoW 경로 뒤에 `_assign_words`로 넘어가는 단어 비율(LXS-01의 MSI 이득). 측정: `align_segments`에 `_overlap` 호출 카운터와 타이머를 달아 비영어 긴 회의 1개에서 잰다.
- `Lexicons._load_raw`의 비용과 모듈 수준 캐시 유무. lexicons.py grep이 721행에서 잘렸다. 305행과 text_metrics.py:1458을 감싼 루프·호출 빈도도 직접 읽지 못했다. 측정: 호출처별 `tokenize` 횟수(프로파일 callers)와 JSON 로드 시간.
- `stt.plan_chunks(..., diar=ctx.diar_segments)`와 DiCoW `_decode_windows`의 특징 계산이 diar나 창을 반복 주사·재계산하는지 읽지 못했다. 측정: quick meeting에서 plan_chunks 타이머, 화자 간에 (a, b)가 같은 DiCoW 창의 수.
- interaction `_overlap` 774,253회(60분)가 `_attach_segment_ids`와 `overlaps_with` 사이에 어떻게 나뉘는지. 측정: 프로파일의 callers 분해(mf_60min.pstats).

**[EVI] 오디오 이벤트 · 웃음 · 상호작용 · 주 화자**

- 실제 파일에서 anchor 창이 모든 type에서 threshold 미만인 비율(EVI-01의 이득을 결정한다): quick 6종과 긴 회의의 창 점수를 한 번 저장해 가지치기 후 필요한 창 수를 오프라인으로 센다.
- AST의 한 창 출력 행이 같은 batch 크기에서 batch 동료와 slot에 무관한지(fp16 CUDA, fp32 CPU): MSI에서 같은 창들을 순서를 섞고 중복으로 채운 batch 8로 돌려 행별 `np.array_equal`을 본다.
- transformers 5.22.2의 `ASTFeatureExtractor`가 torchaudio kaldi fbank(dither 0, CMN 없음), 고정 mean / std, 1024 프레임 zero pad 후 정규화를 쓰는지와 `_extract_fbank_features(waveform, max_length)` 시그니처: 이 PC에는 torch가 없고 .venv를 읽지 않아 4.x 지식에 의존했다. MSI에서 소스 확인 + EVI-03의 비트 테스트로 확정한다.
- fbank의 행 위치 / 텐서 크기 불변성(MKL rfft, `torch.mm`, 벡터화 log의 SIMD 꼬리): 전체 창에 대한 `np.array_equal` 테스트를 thread 수 1과 기본값에서 돌린다.
- pageable 메모리에서 `Tensor.to('cuda')`가 stream을 동기화하는지(EVI-02의 큐 깊이에 영향): forward를 launch한 직후 다음 `.to()`의 소요 시간을 `perf_counter`로 잰다.
- AudioEventsStage 5.06 s(AST load 2.05)와 tail 목록의 audio_events 2.77 s / text_metrics 3.75 s가 서로 다른 측정 배치로 보인다: 같은 run에서 synchronized timer로 AST load, 창, laya load의 시작과 끝 시각을 찍어 EVI-02의 상한을 확정한다.
- AST의 attention 구현(sdpa 또는 eager)과 batch당 launch 수 및 launch 시간 비중: `tagger.model.config`와 profiler로 확인한다. eager라면 sdpa 전환은 kernel이 바뀌는 E3이므로 A/B가 필요하고, launch 비중이 크면 고정 모양(8, 1024, 128) forward의 CUDA graph를 검토할 수 있다.
- MSI의 NumPy 주 버전(EVI-12의 고정 방향): `np.__version__`.
- DiCoW를 쓴 실제 100분 회의의 N(STT segment), D, Tn, E: EVI-04 / 05 / 06의 실제 크기를 정한다. 기존 출력 JSON에서 세면 된다.
- text_metrics가 segment마다 `is_question`을 다시 호출하는지(interaction이 `ctx.segment_flags[i]['is_question']`에 이미 저장한다): text_metrics.py를 grep해 확인하고, 그렇다면 flag를 재사용한다(다른 unit 소관).

**[TXL] 텍스트 라이브러리**

- laya가 parsed tokenizer cache를 어떤 함수와 key로 두는지(TXL-01의 전제)는 확인하지 못했다. MSI의 site-packages에서 laya source를 읽고, tokenizer만 먼저 load한 뒤 `laya.load`의 tokenizer 단계 시간이 사라지는지 timer로 잰다.
- DiCoW batch의 encoder 대기가 1 s 이상의 단일 GIL-free sync인지 확인하지 못했다(speaker_stt.py 미독). batch별로 encoder queue 직후부터 첫 sync 반환까지의 시간을 timer로 잰다.
- Laya 첫 predict의 0.29 s가 CUDA 초기화인지 Python lazy import인지, 입력 shape별인지 알 수 없다. MSI에서 dummy predict 뒤 첫 실제 predict 시간을 재고 cProfile로 첫 호출의 self time을 본다.
- 회의 item의 text_metrics 1.15 s가 preload 대기, 첫 predict, accent, 순수 text 작업으로 어떻게 나뉘는지 기록에 없다. 단계 안에 부분 timer를 넣어 잰다.
- `audioanalizer.text.tokenize`의 import self time과 prosody child process가 이 module을 import하는지 확인하지 못했다. MSI에서 `python -X importtime`으로 parent와 child를 각각 잰다.
- words_th.txt의 최장 단어 길이(`max_len`)와 긴 Thai 파일의 tokenize 시간을 모른다. `ThaiSegmenter.max_len`을 출력하고 Thai 60분 transcript로 `segment_run` 누적 시간을 잰다.
- data/lexicons/*.json의 크기, 언어별 `_initial` marker 수, stopword 수를 보지 않았다(TXL-05의 '약 24개'는 profile 호출 수에서 역산한 추정이다). 파일을 읽어 세고 `json.loads` 시간을 잰다.
- 실제 transcript에서 끝 문장부호 없는 segment의 비율(route별: Whisper, Granite, Qwen3-ASR, DiCoW)을 모른다. quick suite 출력 JSON에서 세면 TXL-05와 TXL-06의 실제 이득이 정해진다.
- 실제 회의에서 서로 다른 (token, lang) 수 대 word 수의 비율(TXL-03의 hit rate)을 모른다. 긴 회의 transcript로 `cache_info()`를 찍는다.
- jieba의 첫 사용 초기화(사전 build 또는 temp 폴더의 cache 읽기) 시간과 그것이 어느 stage에 떨어지는지 MSI에서 재지 않았다. zh 파일 1건으로 interaction / text_metrics timer와 첫 `posseg.cut` 시간을 잰다.
- text_metrics `_units`(584-599)는 NFC로 정규화된 token을 정규화하지 않은 text에서 `find`한다. STT가 NFD를 내면 `at = -1`이 되어 word 대응이 앞 unit으로 떨어진다. 이 unit 밖이라 finding으로 올리지 않았다: NFD 입력 test로 확인이 필요하다.

**[MED] 미디어 · ingest**

- MF AAC 디코더가 ReadSample마다 내는 frame 수와 블록당 Python 시간: extract_mp3에 블록 수 counter와 reader / meter / int16 / WriteSample별 timer를 넣어 IS1009a mp4(12분)로 잰다.
- extract_mp3의 병목이 주 스레드인지 MP3 encoder(MF 스레드)인지: WriteSample이 막힌 시간과 Finalize 시간을 잰다. encoder가 병목이면 MED-01 / 02의 wall 이득이 줄어든다.
- 설치된 scipy의 sosfilt와 upfirdn, 그리고 miniaudio의 cffi 호출이 GIL을 푸는지: 같은 일을 1 / 2 스레드로 돌려 scaling을 잰다.
- pyminiaudio `stream_file`이 chunk마다 새 buffer를 주는지, ma_decoder 초기화가 mp3 전체를 scan하는지(.venv를 읽지 못해 확인하지 못했다): 패키지 source를 읽고, chunk를 보관한 뒤 값이 유지되는지 테스트한다.
- sink writer가 받은 sample 크기에 따라 mp3 바이트가 달라지는지: 같은 PCM을 1,024 frame과 32,768 frame 단위로 써서 sha256을 비교한다.
- MSI CPU의 SHA-256 처리량(SHA 확장 유무): 1 GB 파일로 `sha256_of`를 잰다.
- 실제 음성에서 true-peak 블록이 skip되는 비율(`_tp_bound` 조건): `_true_peak` 호출 수 대비 `resample_poly` 호출 수를 센다.
- 100분 stereo 입력에서 ingest가 실행 전체의 peak RAM인지(GPU mode, model-free mode 각각): 단계별 peak working set을 기록한다.
- dr_mp3의 decode 속도와 16 kHz가 아닌 입력의 ingest 분해(decode / meter / resample): 60분 44.1 kHz stereo mp3로 MSI에서 timer를 잰다. campaign은 16 kHz 입력만 측정했다.
- MF의 첫 audio sample timestamp가 0보다 클 때 앞쪽 offset이 무음으로 채워지지 않는다(winmf.py:470-472): 실제 mp4에서 첫 timestamp를 기록해 video 시간축과의 차이를 확인한다.

**[LME] 메모리 · 자료구조 · 직렬화**

- 주 프로세스 RSS 피크(4925 MB)가 어느 구간인가(STT 로드, 꼬리의 laya 로드, 프런트)? 20 ms 간격의 psutil 샘플링 스레드와 스테이지 경계 표시로 잰다.
- ls_other(4003 MB)가 단일 모델 항목(2623-2686 MB)보다 약 1.3 GB 높은 원인은 무엇인가? Whisper 로드와 해제 뒤 Granite를 로드하는 단독 스크립트에서 해제 뒤 RSS가 기준선으로 돌아오는지 본다.
- registry의 'peak RAM'은 working set인가 commit인가? 측정 스크립트의 psutil 필드(peak_wset 또는 peak_pagefile)를 확인한다.
- 벤치나 API 사용처 중 한 프로세스에서 runner.run을 두 번 이상 부르는 것이 있는가(LME-04)? bench 드라이버를 읽고, 있다면 두 번째 실행의 max_memory_reserved를 잰다.
- LanguageId._classifier를 언어 ID 스테이지 뒤에 다시 쓰는 코드가 있는가? ECAPA의 CUDA 크기는 얼마인가? `_classifier` Grep과 del 전후의 memory_allocated로 확인한다.
- 해제 0.92 s(6회)에서 gc.collect와 empty_cache의 몫은 각각 얼마인가? 호출마다 perf_counter를 따로 찍는다.
- 프로세스의 '시작과 종료 1.3 s' 중 종료 몫(인터프리터 정리, 종료 시 GC, CUDA 컨텍스트 해제)은 얼마인가? cli의 마지막 줄 시각과 프로세스 종료 시각의 차이를 드라이버에서 잰다.
- MSI의 numpy에서 `einsum('ij,ij->i')`와 `mean(axis=1)`이 base 포인터 정렬과 무관하게 비트 동일한가(LME-01)? 오프셋을 바꾼 버퍼로 array_equal 테스트를 한다.
- config의 `timeline_resolution_sec`, `affect_timeline_sec` 기본값을 읽지 못했다. 100분 출력의 `ActivityFrame`, `ArousalFrame` 개수는 T를 이 값으로 나눈 수이므로 config.py에서 확인한다.
- MSI의 설치 RAM은 얼마인가? 100분 파일에서 자식의 전체 길이 float64(LME-01 추정 2.3-3.1 GB)와 주 프로세스를 합쳐 스왑 없이 들어가는지 장시간 항목의 peak RAM으로 확인한다(open lead 1: 5분보다 긴 회의는 잰 적이 없다).

**[DEV] 벤치 · 평가 · 테스트 · A/B 하니스**

- 테스트 135 s (MSI) / 약 5분 (노트북)의 분포를 모른다: MSI 게이트 job에서 `pytest --durations=50 --durations-min=0.5`를 한 번 돌려 파일별 합을 구한다 (DEV-01, 02, 06, 07의 실제 크기가 여기서 정해진다).
- ls_other의 peak RAM 4003 MB가 fleurs_en_us 2623 MB보다 1380 MB 높은 원인: `load_items` 직후와 각 모델 load 직후의 PeakWorkingSetSize를 한 실행에서 찍는다 (parquet 전체 읽기 대 Whisper detection load).
- ESB / VoxPopuli parquet shard의 크기와 row group 수: `pq.ParquetFile(f).metadata.num_row_groups`, `row_group(0).num_rows`, 파일 크기를 MSI에서 읽는다.
- run_asr에서 Stt가 세션 사이에 모델을 유지하는지 (stt.py:854-866 `_release_idle` / `_release`를 읽지 않았다): 2세션 run_asr에 `AB_WRAP`으로 `from_pretrained` 횟수를 센다. 세션마다 다시 load한다면 full suite에서 세션당 수 초의 load가 반복된다.
- R53의 'run_asr에서는 모델이 preload되는 동안 VAD가 돈다'와 run_asr.py:295-297 (stage를 직접 호출, `prefetch` 호출 없음)이 맞지 않는다: run_asr 실행에서 `Stt.prefetch` (stt.py:480)가 불리는지 AB_WRAP으로 확인한다.
- Whisper `EnglishTextNormalizer`의 단어 1개 호출 비용과 호출 간 무상태 여부: 회의 하나의 토큰열을 memo 유무로 비교하고 `timeit`으로 호출당 시간을 잰다.
- arm tgz에 MSI용 (cpython-312) pyc가 들어 있는지, 새 arm 첫 import의 컴파일 시간이 얼마인지: 새로 푼 arm에서 `-X importtime`을 두 번 연속 돌려 차이를 본다.
- ab_run child 추적 스레드의 실제 부하: 회의 항목을 polling 5 ms와 100 ms로 교대 실행해 STT 단계 시간과 wall을 비교한다.
- 기본 캐시 폴더 (`_pkgmap`, `_tfimport`)에 대한 동시 쓰기가 원자적인지 (xdist worker 여러 개가 같은 환경에서 처음 import할 때): 해당 모듈의 쓰기 코드를 읽거나 worker 4개로 빈 캐시에서 시작해 본다.
- `align`의 int32 / uint8 kernel 이득: 1만 x 1만과 2만 x 2만 무작위 스트림에서 전후 시간을 MSI에서 잰다.

**[FTS] 파인튜닝 스크립트**

- MSI 작업 runner(D:/aa-train)가 학습 작업을 어떻게 멈추는가(강제 종료, Ctrl-C, 그 밖의 방식)는 저장소의 ops/에서 찾지 못했다. FTS-07의 이득은 여기에 달려 있다. runner 스크립트와 train.log의 마지막 줄(stopped by ... 의 유무)로 확인한다.
- 학습 처리량의 실제 값(metrics.jsonl의 audio_x_realtime, tokens_per_s, gpu_mem_gb와 ecapa_finetune 로그의 steps/s)은 저장소의 ops/, bench/, docs/ 에 없다. MSI의 run 폴더에서 읽어 FTS-03, 04, 06, 08의 이득을 산정해야 한다.
- whisper_lora와 ecapa_finetune이 GPU에 묶이는지 dataloader에 묶이는지 모른다. --workers를 4에서 8로(ecapa는 6에서 10으로) 바꿔 steps/s가 변하는지와 GPU 사용률로 판정한다. dataloader에 묶인다면 trim된 float32 PCM의 memmap cache(E0, 디스크 수십 GB)가 후보가 된다.
- CUDA autocast(bf16) 안에서 fp32 입력의 matmul이 bf16으로 내려가는지(FTS-04의 전제)를 MSI에서 `z.dtype` 한 줄로 확인해야 한다.
- Windows 빌드의 torch에서 sdpa가 attention 행렬을 저장하지 않는 kernel을 쓰는지 모른다. FTS-03의 `none`과 `encoder` 선택지의 메모리는 `torch.cuda.max_memory_allocated()`로 재야 하고, GCP A100이 40 GB인지 80 GB인지도 확인이 필요하다.
- transformers 5.22.2에서 Whisper의 gradient checkpointing이 module별 `gradient_checkpointing` 속성으로 꺼지는지 확인이 필요하다(encoder와 decoder 각각).
- whisper_eval 단독 프로세스의 peak CUDA를 모른다. R87의 2-stack beam search(token-exact, 1.10-1.46x, +1.2 GB)가 평가 도구에서만 여유 안에 들어오는지는 `torch.cuda.max_memory_allocated()`와 `stt_models.Whisper.transcribe_many`(1612행, 본문 미확인)의 hyp 동일성 검사로 판단한다.
- 학습은 bf16으로 반올림된 base 위에서 adapter를 맞추고 배포는 fp32 merge 후 fp16이다. 이 불일치가 정확도에 주는 영향은 모른다. --dtype fp16 학습과의 A/B가 필요하다(E3).
- accent_norms 실행 때의 sys.path 길이와 worker 시작 시간: `len(sys.path)` 출력과 worker 안의 `-X importtime`으로 측정한다. cv27acc-all/en의 record 수는 stats.json에 있다.
- MSI의 Python 3.12 tarfile.py에서 stream 모드의 `next()`가 `self.members`에 append하는지 소스로 확인한다(FTS-12). English archive의 member 수 M도 present_clips.txt의 줄 수로 확인한다.
- cv_prepare 추출 pass의 시간 구성(inflate, tarfile의 Python 루프, 디스크 읽기, clip 쓰기와 Defender 검사)을 모른다. 2 GB prefix에 cProfile을 한 번 돌리면 FTS-16의 판단 근거가 나온다.
- 화자마다 Vad instance를 재사용할 때 Silero의 상태가 녹음 사이에 초기화되는지(FTS-15)는 vad.py의 호출 경로를 테스트로 확인해야 한다.

**[LOS] OS · 하드웨어 · 런타임 설정**

- ab_run.py의 '피크 CUDA'가 max_memory_allocated인지 max_memory_reserved인지: 파일을 읽어 확인한다. spill은 예약 + torch 밖 사용분이 정하므로 nvidia-smi memory.used와 `\GPU Adapter Memory(*)\Shared Usage` 카운터로 대조한다.
- MSI의 RAM 크기와 가중치의 페이지 캐시 잔류: 레지스트리에 '16 GB' 표기가 있으나 문맥을 확인하지 못했다. 가중치 약 17.3 GiB가 load 사이에 캐시에 남는지는 `_fastload`의 load별 바이트 / 초와 `\Memory\Standby Cache *` 카운터, 연속 두 번 load의 시간 차로 잰다.
- 메인 스레드가 GPU 대기 중 실제로 spin하는지: STT 단계의 프로세스 CPU 초 대 벽시계(스레드별 CPU 시간)로 확인한다.
- 러너가 벤치를 BelowNormal 우선순위로 띄우는지(레지스트리 1.4: Win32_Process Create at BelowNormal)와 그 영향: 같은 항목을 Normal / BelowNormal로 `cli_wall.ps1` 교대 실행해 본다.
- `run_asr` 경로에서 silero import 시점과 다른 스레드의 CPU torch 연산의 순서: import가 끝나는 순간 스레드 수가 기본값에서 1로 바뀐다. 단계 시작마다 `torch.get_num_threads()`를 기록해 실행 간에 같은지 본다.
- ECAPA language ID에서 길이가 제각각인 window마다 cuDNN 실행 계획을 새로 만드는 비용(R63: 거의 모든 window의 길이가 다름): 같은 window를 두 번 연속 돌려 첫 호출과 둘째 호출의 시간을 비교한다.
- pyannote load의 realpath 0.38 s[R29]가 호출 수 때문인지 호출당 지연(필터 드라이버) 때문인지: 호출 수를 세고 LOS-08의 Defender 기록과 대조한다.
- GPU에 묶인 무입력 실행 중 Windows가 실제로 절전에 들어가는지: MSI에서 `powercfg /q`의 절전 시간과 실행 중 `powercfg /requests`를 확인한다.
- 모델 없는 diarization의 GEMM 기반 결정(diarization.py:560-562, 782-783의 argmin)이 OpenBLAS 스레드 수나 CPU 커널에 따라 달라지는지: `OPENBLAS_NUM_THREADS=1`과 기본값으로 model-free JSON을 비교한다.
- `TemporaryDirectory(ignore_cleanup_errors=True)`(ingest.py:51)가 잠긴 mp3를 남기는지: MSI의 %TEMP%에서 `audioanalizer-*` 폴더 수와 크기를 센다.
- Python 3.13의 효과: 두 번째 venv에서 `cli_wall.ps1`로 잰다. 우리 코드는 같지만 모든 의존성 wheel이 바뀌므로 A/B 전체가 필요하다.
- analyze_on_msi.ps1:94의 'Loading weights' 필터가 아직 필요한지: cli.py:80-81 적용 뒤에도 그 줄이 stderr로 나오는지 한 번 실행해 확인한다.

## 부록 B. 분석가가 검토했으나 선행 기록 때문에 후보에서 뺀 아이디어

**[SPK] speaker_stt (DiCoW) · align**

- R124: 1차 단어 색인(`_first_index`)을 실행당 1회 만들고 창별 activity를 near 구간만으로 계산한다. 채택됨.
- R125: DiCoW 창을 8개씩 batch(인코더와 첫 decode), 긴 창 먼저, OOM 시 반분한다. 채택됨.
- R126 / R127: DiCoW sdpa attention과 CUDA-graph decode. 채택됨.
- R128: 다음 batch의 log-mel을 worker thread에서 미리 만든다. 채택됨 (SPK-10은 첫 batch로의 확장이다).
- R67: DiCoW 인코더 출력 기억은 출력이 화자 마스크에 의존해 기각. `remember_encoding = False` 사유가 그대로 유효하다.
- R130: timestamp token 없는 DiCoW, 게이트 해제, 파이프라인 단어와의 hybrid는 정확도 사유로 기각. 유효하다.
- R142: AST를 DiCoW 옆에서 load하면 시간만 이동해 기각. 유효하므로 DiCoW 구간에 다른 GPU 작업을 겹치는 안은 내지 않았다.
- R21: DiCoW fp32→fp16 cast를 GPU에서 통째로 하면 peak CUDA가 두 배가 되어 기각. 유효하다.
- R138: interaction의 all-pairs 재작성은 다른 unit의 항목이다. align의 W·D 스캔과는 별개다.
- FDDT의 `m @ scale`을 one-hot gather나 addcmul로 바꾸는 안: 층당 작은 matmul 2개라 이득이 없고 addcmul은 반올림이 달라질 수 있어 제외했다.
- foreign 구간 안에만 놓인 DiCoW 창의 decode 생략: batch 구성이 바뀌어 E3이고 발생이 드물어 제외했다.
- `batch_windows` 4/16 비교: R131이 미측정으로 이미 적어 둔 항목이라 finding으로 내지 않았다.

**[STB] STT 라우팅: 모델 호출 외의 CPU·데이터 측면**

- R67, R68, R69: 같은 clip의 encoder 재사용, idle Whisper 유지, 감지 encoding의 host 보관은 채택되어 있다. STB-04와 STB-05는 그 위에 남은 decoder step 반복과 샘플 복사본만 다룬다.
- R70: 감지에서 다음 clip의 feature를 미리 만드는 것은 채택되어 있다. Whisper 경로의 decode clip에 같은 방식을 쓰는 것은 feature가 clip당 7-11 ms이고 R70, R90이 이득 없음을 기록해 제안하지 않는다.
- R112, R113: speech LLM의 청크와 sparse part의 batch decode는 채택되어 있다.
- R115: catch-all을 단순히 먼저 돌리는 것은 sparse 기준이 바뀌어 여전히 부정확하다. STB-02는 검사를 미루는 다른 구성이다.
- R116: 대체 언어 decode의 exact 지름길은 데이터 측에서도 없다. `decode_with_fallback`이 실패한 시도 중 가장 확률 높은 것을 남기므로 어느 시도도 점수 없이 건너뛸 수 없다.
- R82, R84, R90: eager에서는 score pass가 timing pass를 겸한다(stt_models.py:1650-1656). 버려지는 decode의 단어 시각을 미루어도 clip당 `align_words` 약 9-10 ms만 줄고, 채택될 때 pass가 하나 늘어 제안하지 않는다.
- R87: `_whisper_parts`를 `Whisper.transcribe_many`로 묶는 것은 Whisper encoder batch가 bit-exact가 아니어서 제외한다.
- R120, R121: 정렬기 batch는 기각 이유(출력 변화, RAM +25-28 %)가 그대로다. 정렬 호출 수는 청크당 1회로 데이터 측에서 줄일 수 없다.
- R73: 감지 호출 수는 exact하게 줄일 수 없다. unknown 청크는 route를, check 청크는 `_span_choice`와 `combine_opinions`를 감지 결과로 결정한다.
- R114: sparse 재decode, minority 재decode, span 검사는 정확도 결정이라 손대지 않는다.
- R20: `re` cache 확대는 기각됐다. STB-06은 cache 크기가 아니라 호출 지점의 pattern 보관이다.
- `_to_stt_rate`: ingest가 16 kHz float32를 주면 복사와 재표본화가 없어 stt와 speaker_stt의 중복 호출에 비용이 없다.
- speaker_stt는 1차 transcript의 단어를 쓰므로(speaker_stt.py:466, `format_max_shift_sec`) 영어 회의에서도 1차 정렬 결과는 죽은 작업이 아니다.

**[LCP] 임계 경로 · 동시성 · 구조적 선택지**

- R30 pyannote load prefetch, R31 `_AHEAD` (language ID 를 load 대기 안으로, TF32 off), R4 `FRONT_LOADS` 뒤의 stt-imports: 채택됨.
- R32 prosody `_BESIDE`, R34 prosody child process, R33 laya preload, R35 gc.freeze: 채택됨.
- R9, R10 CLI 시작부터의 warm import (torch thread, torch-free 모듈 thread): 기각. import 는 GIL 바운드라 겹쳐도 번갈아 돌 뿐이라는 이유가 그대로 유효하다.
- R37 tail 의 추가 겹침과 1 ms switch interval: text_metrics 를 audio_events 옆 thread 로 돌리는 안도 같은 GIL 경합에 걸린다. 다시 제안하지 않는다.
- R38 STT 를 diarization 앞으로: STT 가 `ctx.diar_segments` 를 읽으므로 exact 가 아니다.
- R39 front 의 pyannote 대기에 다른 torch 일을 넣기: import 가 GIL 을 쥐므로 유효하다.
- R141 AST 를 main 에서 일찍 load, R142 AST 를 DiCoW 옆에서 load: 기각. LCP-04 는 AST 가 아니라 laya 를 옮기는 안이다.
- R145 laya.load 를 밖에서 자르기: tokenizer `from_file` 이 GIL 을 놓지 않는다. child process 로도 옮길 수 없다(파싱된 객체를 넘기려면 다시 파싱해야 한다).
- detection 용 Whisper load 를 pyannote run 옆 thread 로: R19 때문에 불가하다. 구성 중 default dtype 이 fp16 으로 바뀌는 동안 main 의 pyannote 추론이 default dtype tensor 를 만든다.
- (c) Whisper 를 Granite / Qwen3-ASR 와 함께 상주시켜 재load 를 없애기: 2944 + 4412 / 3888 MB 로 6 GB 를 넘는다. route 순서 변경은 R115 로 기각됐다.
- (d) free-threaded Python: 의존 패키지 지원이 불확실하고 R19 의 default dtype 경합이 커지며 대상 장비가 3.12 다. 지금은 채택할 수 없다.
- AST feature 를 child 에서 미리 계산: child 에 torch import (+2 s, RAM 증가)가 필요하고 feature 는 이미 forward 와 겹쳐 있다(opt-feat-overlap).
- JSON 쓰기: `model_dump_json` 은 60분에 0.011 s (laptop profile)라 손댈 것이 없다.
- GPU 작업을 두 프로세스로 나누기: Windows 가 GPU 메모리를 paging 한다(registry 1.4절).

**[STA] STT 라우팅: 제어 흐름과 모델 호출 회계**

- R67: Whisper가 마지막 encoding을 기억한다(veto, 대안 언어 decode, ValueError 재시도, 소수 언어 재디코드에서 encoder 1회). 채택됨.
- R68: 검출 Whisper를 idle로 두었다가 Whisper tier가 먼저 돌면 재사용한다. 채택됨. STA-03은 Whisper tier가 없을 때의 경우이다.
- R69: 검출 encoding을 host에 보관해 catch-all decode에 seed한다. 채택됨. STA-05는 한도의 쓰임새만 다룬다.
- R70: 다음 clip의 log-mel features를 GPU encoder와 겹친다(`detect_language(ahead=)`). 채택됨.
- R112, R113: speech LLM chunk와 sparse part의 batch 디코드(`_decode_ahead`, `_llm_parts`). 채택됨.
- R115: catch-all Whisper를 무조건 먼저 돌리는 안은 sparse 검사 기준이 바뀌어 기각되었고 그 이유는 유효하다. STA-03은 수용을 미루는 조건부 변형이다.
- R116: 대안 언어 decode의 시도를 점수 없이 건너뛰는 안과 rescoring 범위 제한은 기각되었고 그 이유는 유효하다. STA-01은 상계와 전체 재실행을 쓰는 다른 방법이다.
- R87, R90: Whisper chunk batch와 `encode_next`는 기각되었다. 다시 제안하지 않는다.
- R102, R110: Granite 3행 batch와 Qwen3-ASR 1행. 행 구성을 바꾸는 안(남는 1개 chunk를 batch에 넣기 포함)은 E3이라 제안하지 않는다.
- R120, R121: aligner batch는 기각되었다. `_align_untimed`의 호출 수는 segment마다 clip이 달라 줄일 수 없다.
- R72: 검출의 token id 보관과 graph step은 기각되었다. 검출 호출 자체는 모든 분기가 `heard`에 의존하여 가지치기할 수 없음을 확인했다.
- R124: speaker_stt의 first-pass 단어 index는 채택되었다. first-pass의 모델 호출 중 DiCoW 회의에서 생략 가능하다고 증명되는 것은 없다.
- 검토 후 스스로 기각: 두 Whisper load 사이에 가중치를 host에 두는 안(RAM +3.1 GB), 소수 언어 재디코드를 위해 Whisper를 aligner와 함께 올려 두는 안(peak CUDA +5 % 초과 추정), DiCoW 회의에서 Whisper chunk의 aligner 재timing 생략(`borrow_format`이 시작 시각에 의존하여 정확하지 않다).

**[SMW] STT 모델: Whisper 계열 (Whisper large-v3 · DiCoW)**

- R67, R69: 마지막 encoding 기억과 검출 encoding의 host 보관은 채택되어 있다 (`_encode`, `kept_encoding`, `seed_encoding`).
- R70, R128: 검출과 DiCoW의 feature 미리 만들기는 채택되어 있다. feature 계산 자체(7.3 ms/clip)를 줄이는 정확한 방법은 찾지 못했다.
- R72: `_language_probs`의 `ids`, `idx` tensor를 device에 보관하는 안과 검출 decoder step의 graph는 정확하지만 빠르지 않아 기각되었다. 사유가 그대로 유효하다.
- R73, R85: 검출 encoder만 sdpa로 돌리는 안을 검토했다. 언어 확률이 반올림 수준으로 바뀌어 규칙 (1)을 깨므로 제안하지 않는다.
- R87: encoder batch와 검출 decoder step batch는 bit 동일이 0행이라 제안하지 않는다. 묶은 beam search만 SMW-04로 새 각도에서 다룬다.
- R73: 짧은 clip의 encoder를 30 s보다 짧게 돌리는 안은 모델 출력이 바뀌는 E3이고 transformers가 3000 frame을 요구하므로 제안하지 않는다.
- R74, R125: `transcribe_many`의 batch encoder와 temperature 0 decode는 DiCoW에 채택되어 있다.
- R75: sampling seed는 채택되어 있다. SMW-06은 attempt별 seed라는 다른 각도이다.
- R76, R78, R81: self-attention만 reorder, 입력당 cross K/V, reorder graph는 채택되어 있다.
- R77, R79: `_WhisperGraph`와 eager step은 채택되어 있다.
- R80: step당 isin 제거는 채택되어 있다. SMW-09는 호출 간 cache이다.
- R82, R83: eager에서 score pass와 timing pass의 통합, hook으로 head weight 수집은 채택되어 있다.
- R84: GPU median filter와 anti-diagonal DTW는 채택되어 있다. numba DTW(새 의존성과 import 비용)와 prefix-sum 행 단위 DTW(합산 순서가 바뀌는 E2, 경로 결정이 뒤집힐 수 있음)는 검토 후 제안하지 않는다.
- R88: beam loop에서 다음 forward를 먼저 queue하는 안은 정확하지만 1 % 이내라 기각되었다.
- R89: fused reorder는 60 token 이후 25-35 % 손해라 기각되었다.
- R90: 이 clip의 DTW 옆에서 다음 clip의 encoder를 돌리는 안은 이득이 없어 기각되었다. clip 내 DTW를 thread로 빼는 변형도 GIL에 묶여 같은 결론으로 본다.
- R91: 표준화에서 `np.std`의 평균 재사용은 잡음 범위라 기각되었다.
- R92: `LogitsProcessorList`의 `inspect.signature` cache는 0.06 s라 버려졌다.
- R93: `return_token_timestamps`, `output_attentions`, faster-whisper는 정확성, 메모리, license로 기각되었다.
- R115: catch-all Whisper route를 먼저 돌리는 안은 sparse check 기준이 바뀌어 기각되었다. SMW-07은 순서를 바꾸지 않는다.
- R116: 실패한 temperature를 건너뛰는 정확한 지름길은 없다. SMW-05, SMW-06은 E3으로 명시한 다른 각도이다.
- R126, R127, R86: DiCoW의 sdpa와 graph decode는 채택, replay step 안의 sdpa는 기각되었다.

**[VAD] VAD**

- R45: 두 pass를 `torch.inference_mode` 아래에서 실행: 채택됨.
- R46: 구간당 `audio_forward` 한 번 + warm-up 2회: 채택됨, 지금은 fallback 경로다.
- R47: `_silero_batch`의 stateless front를 block으로 실행(`thnn_conv2d`, scalar 경로 sigmoid): 채택됨.
- R48: front를 worker 4개에, BLOCK 512, MIN_ROWS 64: 채택됨. 6 worker와 2048창 block은 기각됨.
- R49: energy VAD의 frame RMS를 8192 frame chunk로: 채택됨.
- R50: 2차 pass 제거는 정확도 손실로 기각됨(FLEURS ja CER 9.70 대 14.39). 유지한다.
- R51: torch intra-op 스레드 2, 4: 세 번 기각됨(4 스레드는 확률이 바뀐다).
- R52: Silero ONNX 모델: onnxruntime 미설치로 미시도. 새 의존성이고 비트 동일을 보장할 근거가 없어 제안하지 않는다.
- R30: VAD의 Python loop 옆 pyannote 로드(bg-loop): 기각됨.
- rfft 기반 STFT나 oneDNN conv로 front를 줄이는 안: 합산 순서가 바뀌어 R47의 기각 이유(마지막 비트 차이)가 그대로 적용된다.
- LSTM의 두 addmm을 [x, h] 연결 GEMM 하나로 합치는 안: 합산 순서가 바뀌는 E2이고 확률이 threshold 비교에 들어가므로 R47과 같은 이유로 제외한다.
- `_steps` 호출을 더 크게 묶는 안: block 256-8192에서 시간이 같다(R47). 비용은 step 내부에 있다.
- 맨 앞이 아닌 rescan 구간에서 1차 pass의 front 출력 재사용: 구간 시작이 512k + 480이라 창 격자와 STFT frame 위치가 어긋나 불가능하다(`speech_pad_ms` 30이 기본값이고 바꾸면 출력이 달라진다).
- 16 kHz resample의 stage 간 중복(vad.py:119, language_id.py:163, stt.py:2265): ingest가 항상 16 kHz를 주므로 파이프라인에서는 실행되지 않는다.
- VAD 뒤에 남는 worker 스레드 4개(R54): queue에서 대기할 뿐이라 측정 가능한 비용이 없다.
- silero import가 남기는 프로세스 전역 `set_num_threads(1)`(R41, R54): 올리면 다른 stage의 CPU 연산 비트가 바뀔 수 있어(R51) 이 unit에서는 제안하지 않는다.

**[SML] STT 모델: 음성 LLM (Granite · Qwen3-ASR) · 정렬기 · 로더**

- LOAD_ON_DEVICE / device_map load: R15 채택됨.
- _fastload의 pinned readinto와 thread별 파일 핸들, 블록 끝 한 번 대기: R16, R17 채택됨.
- _dtypelock의 construction 직렬화: R19 채택됨(정확성 가드).
- _StepLogprobs(step별 log-prob 기록): R96 채택됨.
- _trim_cuda_cache(512 MiB slack): R97 채택됨.
- _GraphGreedy의 CUDA graph replay, 공유 graph pool, 새 capture 전 해제: R98, R99 채택됨.
- decode_rows의 prompt별 단독 prefill: R100 채택됨.
- ALIGN = 64: R101 채택됨.
- ROW_BUDGET 160 MiB, BATCH_AHEAD 12, Granite 3행: R102 채택됨.
- sparse part의 batched decode(_llm_parts): R113 채택됨.
- Granite의 output_scores 제거: R103 기각(빠르지 않음), 사유 유효.
- generate의 static cache / cudagraphs compile: R104 기각(13-46 % 느림), 사유 유효.
- padded batched generate, batch 8: R105 기각(text 13-15/18, 메모리), 사유 유효.
- replay를 host 읽기 전에 queue: R106 기각(GPU-bound), 사유 유효.
- Qwen3-ASR batched rows 기본값: R110 기각(FLEURS ko 오류 1건), 새 각도 없음.
- Qwen3-ASR processor 내부 padding: R109 기각(STFT 끝 변화), 사유 유효.
- aligner의 batch(자체 padding, processor padding): R120, R121 기각(출력 변화, 속도 이득 없음, RAM +25-28 %), 새 각도 없음.
- state_dict 전달, load_file 직접 GPU: R23 기각. SML-06은 transformers에 state_dict를 넘기지 않는 다른 방식이다.
- mmap / cudaHostRegister load: R24 기각, 사유 유효.
- loading thread 수 2/8: R22 기각, 사유 유효.
- re._MAXCACHE 확대(load의 가중치별 pattern): R20 기각, 사유 유효.
- DiCoW fp32 -> fp16 전체 cast: R21 기각, R16으로 대체됨.
- Granite feature를 worker thread에서 미리 만들기: Whisper의 같은 시도(R70)가 이득 없음이고 Granite decode는 GPU 92 % busy라 제안하지 않는다.
- processor 생성을 from_pretrained 옆 thread로: R6(동시 lazy import)과 R19(기본 dtype) 위험, GIL-bound라 제안하지 않는다.
- aligner load를 마지막 route와 겹치기: 두 모델이 함께 올라가 peak CUDA가 늘어 제안하지 않는다.
- keywords prefix의 KV 재사용: prefill의 kernel shape이 바뀌어 E3이고 기본 설정(keywords 없음)에서는 이득이 없어 제안하지 않는다.

**[LGP] 모델 수명 주기와 VRAM 타임라인**

- tier 사이 release의 `empty_cache` 생략(캐시 재사용): Whisper의 캐시는 13-20 MB segment라 Granite의 큰 tensor가 재사용하지 못하고 reserved가 2.9 + 4.4 GB로 넘친다. R97의 근거가 그대로 성립하므로 제안하지 않는다.
- detection Whisper를 Whisper tier가 먼저일 때 재사용: R68 ADOPTED.
- detection의 encoder 출력을 host에 보관했다가 catch-all Whisper에 seed: R69 ADOPTED.
- catch-all Whisper route를 먼저 실행해 load 1회 절감: R115 REJECTED (sparse check 기준 변경). LGP-04는 판정 위치를 유지하는 다른 각도다.
- Whisper 가중치를 host로 park했다 복귀: 2.9 GB D2H가 재로드 1.22 s보다 싸지 않다 (R23, R24의 floor 수치와 같은 결론).
- device_map 직접 로드, `_fastload`, handle 유지: R15, R16, R17 ADOPTED. AST 로드: R18 ADOPTED.
- 모델 구성의 default dtype 직렬화: R19 ADOPTED (`_dtypelock`).
- pyannote prefetch와 LID를 TF32 off로 앞세움: R30, R31 ADOPTED.
- detection Whisper load를 pyannote 실행 옆으로: 2.09 + 2.94 GB로 피크 규칙을 넘고, 그 창은 `stt-imports`가 이미 3.83 s 쓰고 있다 (R39와 같은 계열).
- LID window의 host sync 4회를 모아 읽기: R64 REJECTED (약 20 ms, launch-bound). ECAPA padded batch: R63 REJECTED.
- AST를 일찍 또는 DiCoW 옆에서 로드, tail 배치 변경: R141, R142, R37 REJECTED. Laya 로드 절단: R145 REJECTED.
- 다음 clip encoder를 미리 queue: R90 REJECTED. Whisper 2-stack: R87 SET ASIDE (메모리).
- Granite row 수와 budget: R102 ADOPTED (3 rows). 4 rows는 headroom 때문에만 기각되었고 LGP-06은 headroom이 생긴 뒤의 재시도다.
- gc.freeze: R42 계열 ADOPTED (STT 이후 수집 0.29 s). release의 `gc.collect()`는 cycle 회수에 필요하므로 유지한다.
- cuDNN autotuner, channels_last, 짧은 마지막 embedding batch: R57, R58, R59 REJECTED.

**[DIA] 화자 분리**

- chunk당 ResNet 1회와 꽉 찬 batch(`_embeddings_per_chunk`)는 R57로 채택됐다. 마지막 batch를 짧게 두는 안은 cuDNN의 새 batch 모양 비용(약 38 s) 때문에 기각됐고 그 이유가 유효하다.
- pyannote load의 background thread(`Diarization.prefetch`)는 R30, `FRONT_LOADS`로 import를 직렬화하는 것은 R4, torchmetrics의 transformers 차단(`_tmimport`)은 R3으로 채택됐다.
- language ID를 pyannote 대기 안에서 TF32 off로 먼저 돌리는 것(`ahead`)은 R31로 채택됐다. 저하 경로의 불일치만 DIA-17로 새로 적었다.
- cuDNN autotuner(9.6 s 대 3.8 s)와 channels_last(4.6 s)는 R58, R59로 기각됐고 새 각도가 없다.
- embedding ResNet의 TF32/fp16은 R60(미추진, 정확도 위험)이다. E3이고 새 근거가 없어 제안하지 않는다.
- 겹치는 chunk 사이의 conv 공유는 chunk별 centering 때문에 불가하다(R58). centering 이전의 fbank만 DIA-08로 분리했다.
- lightning, pandas, matplotlib, optuna, OpenTelemetry의 stand-in 모듈은 R7, R8(정확하지 않음, 수 0.1 s)이다. port(DIA-01)는 별개의 접근이다.
- CLI 시작 시 warm import(R9, R10)는 기각됐다. prefetch를 ingest 앞으로 당기는 안은 R30의 bg 행에서 load 옆의 ingest가 0.16 s에서 0.47-0.51 s로 늘어난 것으로 보아(GIL 교대) 짧은 파일에서 이득이 없다고 판단해 제안하지 않는다.
- pyannote 대기 시간에 다른 torch 작업을 넣는 안은 R39(import가 GIL을 잡음)로 미추진이며 이유가 유효하다.
- simple diarizer가 prosody의 f0 track을 재사용하는 안은 알고리즘이 달라(E3) 제안하지 않는다. `np.abs(rfft)**2`를 re^2+im^2로 바꾸는 안도 bit-identical이 아니라 제외했다.
- Ward linkage는 `_MAX_SELECTION_WINDOWS = 3000`으로 이미 묶여 있어 100분에서도 pdist 36 MB와 상수 시간이다. cut 평가의 증분화는 profile에서 0.24 s 이하의 상수라 발견으로 올리지 않았다.

**[ECA] ECAPA · 언어 식별**

- R63 padded batch와 길이별 CUDA graph: Conv1d의 reflect padding(ecapa.py:767-773)과 BatchNorm이 lengths를 받지 않아 padding frame이 유효 frame에 섞인다. 기각 사유가 코드로 확인되며 유효하다.
- R64 모든 창을 queue한 뒤 readback해 sync를 아끼는 안(20 ms): launch-bound라 기각. sync 절약만으로는 여전히 이득이 없다(ECA-01, ECA-02는 다른 목적으로 쓴다).
- R31 언어 ID를 diarization의 대기 구간에서 TF32를 끄고 실행: ADOPTED(runner.py:97-102, diarization.py:269-277).
- R39 front의 대기 구간에 torch 작업을 더 넣는 안: import가 GIL을 쥐어 기각. 유효하다.
- R37 thread switch interval 1 ms: 더 느려 기각. GIL 교대 주기 조정은 제안하지 않는다.
- Filterbank의 filter 행렬을 생성 시 한 번만 계산: 포트에 이미 적용돼 있다(ecapa.py:28-29, 536-579).
- 분류기를 (model, device)로 보관: lid(language_id.py:112-118)와 accent(text_metrics.py:467-477)에 이미 있다.
- R24 mmap 기반 가중치 load: 느리고 working set이 늘어 기각. ckpt에도 다시 제안하지 않는다.
- ECAPA의 TF32, fp16, channels_last, cudnn.benchmark, BN을 다음 conv에 접기, CPU 실행: 모두 E2-E3다. R31에서 5번째 자리 변화가 inexact로 판정됐으므로 제안하지 않는다.
- 긴 파일에서 frame 수별 CUDA graph 재사용: graph별 메모리 pool과 graph 수명 함정(1.4절)으로 R63의 결론이 유지된다.

**[TXM] text_metrics**

- R144: `subtract_spans`의 한 번 훑기는 채택됨. 남은 것은 호출 측의 반복 병합(TXM-02, TXM-06)뿐이다.
- R33: laya 로드를 prosody 시작 시점의 스레드로 옮기는 것은 채택됨(`_LOAD_AT`).
- R145: laya.load를 바깥에서 줄이는 것은 토크나이저 `from_file`이 GIL을 쥐어 정확한 절단이 없다. 이유가 여전히 유효하다.
- R36/R37: text_metrics의 텍스트 계산을 GPU 단계나 audio_events 옆 스레드로 옮기는 것은 quick meeting에서 약 0.1 s의 GIL 묶인 Python이라 새 각도가 없다.
- R63: accent batch를 4에서 12로 키우거나 길이별로 다시 묶는 것은 batch 구성과 패딩이 바뀌어 E3다. 제안하지 않는다.
- R105 계열: 모든 화자의 sentiment를 `predict_batch` 한 번으로 합치거나 같은 발화 텍스트를 중복 제거하는 것은 laya 내부 batch 구성이 바뀌어 E3다. 이득도 화자당 약 0.03 s뿐이다.
- laya 로드를 STT 시작으로 더 앞당기는 것은 STT 구간 CUDA 여유가 90-171 MB(R107)라 피크 CUDA 규칙을 어긴다.
- `_read_accent_norms`는 이미 `lru_cache`이고 `_floor_breaks`와 `_mark_turn_context`는 이미 bisect 기반 선형이다.
- `_accent_windows`는 이미 고른 창만 리샘플한다. config.py에 sample_rate 설정이 없어 Context 기본값 16 kHz면 `_resample_16k`는 복사 없는 통과다.
- R138: interaction의 overlaps_with 전체쌍은 다른 단위의 몫이며 레지스트리가 1 s 미만으로 기각했다.

**[DSP] dsp · audio_quality**

- R55: Welch를 256 segment 블록의 2-D rfft로 계산 (채택, rel 1e-12 이내). 블록 구조 자체는 다시 제안하지 않는다.
- R134: f0_track의 탐색 lag만 정규화, run_blocks thread, rms_db 전달 (채택, bit 동일).
- R135 / R136: 화자별 조각 측정 thread 채택, 4 thread 초과와 voice-quality 블록 thread는 기각 (메모리 대역폭, Python pulse walk): 사유 유효.
- R34: prosody를 child process로 (채택). f0_track의 시간 절감이 GPU run의 wall에 거의 안 보이는 이유다.
- true peak의 블록 단위 건너뛰기(gain bound, dsp.py:598-609, 732)는 이미 코드에 있다. DSP-03은 그 단위를 좁히는 것이다.
- hum 검출 결과 재사용: prosody는 `ctx.audio_quality.hum_detected_hz`를 읽는다 (prosody.py:150-154). 중복 호출 없음.
- `_psd_window` cache, `k_weighting_sos`의 meter당 1회 설계: 이미 재사용된다.
- loudness / true peak / clipping을 ingest가 원본 rate에서 한 번 재고 audio_quality가 `ctx.extras['levels']`로 받는다: 중복 없음.
- 검토 후 제외: audio_quality의 `x_lvl`을 prosody와 공유. 8 byte/표본을 모델 단계 내내 붙잡아야 하고 prosody는 child process라 전달 비용이 크다.
- 검토 후 제외: 누적합 기반 RMS track, float32 경로의 level / true peak, decimation 기반 hum PSD. 각각 E2 / E3인데 einsum과 필터가 이미 싸서 이득이 작다.
- R56: audio_quality 0.36-0.42 s (quick meeting). 2026-11-16 15:45 이후 이 단계를 건드린 실험은 없다.

**[RUN] 러너 · Context · 설정 · CLI · assemble · 스키마**

- R30: ingest 끝에서 pyannote load를 thread로 prefetch (ADOPTED)
- R31: _AHEAD로 language_id를 diarization 대기 안에서 TF32 off로 실행 (ADOPTED)
- R32, R33, R34: prosody의 _BESIDE, laya의 _LOAD_AT, prosody 자식 프로세스 (ADOPTED)
- R35: STT 시작 시 gc.collect + gc.freeze (ADOPTED). RUN-02는 그 앞 구간만 다룬다
- R9, R10: CLI 시작 시 warm import와 그 변형 (REJECTED). torch import를 thread로 돌려 자기 모듈 import나 ingest의 Python 구간과 겹치는 안도 같은 이유(GIL만 나눔)로 제외했다
- R38: STT를 diarization 앞으로 옮기기 (STT가 diar_segments를 읽어 exact하지 않음, 유지)
- R37: tail의 추가 겹침과 1 ms switch interval (REJECTED, 유지)
- R33 이력, R142, R145: laya preload를 speaker_stt 시작으로 당기는 안은 '어디서 돌든 약 1 s의 GIL 정지'와 'AST를 DiCoW 옆에 두면 시간만 이동' 논리가 그대로 적용되어 제외했다
- R39: pyannote import 대기를 다른 torch 작업 slot으로 쓰기 (import가 GIL을 쥠, 유지)
- diarization의 GPU 실행 옆에서 Whisper를 미리 load하는 안은 transformers가 load 중 process 전역 default dtype을 바꾸는 문제(_dtypelock) 때문에 추론 중인 main thread와 겹치면 exact하지 않아 제외했다 (registry 외 판단)
- JSON 직렬화와 파일 기록: 60분 프로파일에서 model_dump_json 0.011 s(1.31 MB)이므로 finding이 아니다
- assemble에서 model_construct로 검증을 건너뛰는 안은 numpy 스칼라의 float 변환을 잃을 수 있어 제외했다 (registry 외 판단)
- R138: interaction의 all-pairs overlaps_with (다른 유닛, 유지)

**[LDI] 프로세스 시작 · import · 로딩 인프라**

- R1 `_pkgmap`: packages_distributions의 disk cache는 채택됨 (2.7-3.5 s). 남은 것은 key 계산과 새 환경의 첫 실행뿐이다 (LDI-14).
- R2 `_tfimport`: define_import_structure의 disk cache는 채택됨 (1.3 s). 두 JSON을 하나로 합치는 것은 ms 단위라 제안하지 않는다.
- R3 `_tmimport`와 R4 `Stt.prefetch`/`FRONT_LOADS`: transformers import를 pyannote의 GPU 실행 옆으로 옮기는 것은 채택됨. `stt-imports`가 이미 pyannote 실행 3.8 s를 채우므로 Granite/Qwen3/AST/accelerate class를 더 싣는 것은 시간만 옮긴다 (R142, R39와 같은 사유).
- R9, R10 warm import (torch와 torch-free 모듈을 CLI 시작부터 thread로): 기각 사유(GIL-bound import는 섞일 뿐)가 유효하다. 같은 형태로 다시 제안하지 않는다.
- R6 VAD 중 자유 실행 배경 import: 부분 초기화 모듈 위험으로 접힘. 유효하다.
- R7 lightning / torch._dynamo / sympy 제거용 stand-in: exact하지 않음. sympy는 `from sympy import`로 즉시 쓰이므로 LazyLoader로도 이득이 없다고 본다.
- R15 device_map load, R16-R17 `_fastload`(readinto, pinned buffer, thread당 handle 유지): 채택됨. chunk 크기, thread 수(R22), mmap/cudaHostRegister(R24), `load_file` 직행(R23)은 기각 사유가 유효하다.
- R18 AST를 `_from_pretrained`로 load: 채택됨.
- R19 `_dtypelock`: 채택된 correctness guard. LDI의 thread 관련 제안은 default dtype tensor를 만들지 않는다.
- R20 `re._MAXCACHE` 확대: noise 안. load당 regex 1,264개의 출처는 .venv 밖에서 확인할 수 없어 open question으로만 남긴다.
- R21 DiCoW 전체 모델의 GPU cast: peak CUDA 2배로 기각. 유효하다.
- R34 prosody child (60 s 이상): 채택됨. LDI-04, LDI-12, LDI-13은 그 조건, 기동 시점, import 범위만 다룬다.
- R42 STT 직전 gc.freeze: 채택됨. LDI-03은 그 이전 구간, LDI-06은 종료 구간이다.
- R145 laya.load를 밖에서 자르기: tokenizer의 from_file이 GIL을 잡아 exact한 절단이 없음. 유효하다. laya 내부(.venv)를 읽지 않고는 새 각도가 없다.
- R37 1 ms switch interval, R39 pyannote import 대기 중 torch 작업: 기각 유지.
- model_free.yaml은 `device: cpu`라서 `_resolve_device`가 torch를 import하지 않는다. model-free에서의 torch import 낭비는 없다 (확인함).
- ECAPA 모듈 생성 시 random init을 건너뛰는 안: `nn.init`의 process-wide 대체는 동시에 도는 pyannote load thread에 새므로 제안하지 않는다 (LDI-09는 init을 그대로 둔다).

**[VQP] 음성 품질 · 운율 · 자식 프로세스**

- R133: timeline을 slice로, `_high_arousal`을 searchsorted로 처리 - 채택됨.
- R134: `dsp.f0_track`의 탐색 lag 한정, block 스레드, rms track 전달 - 채택됨.
- R135: 화자별 `_piece_measures`를 thread pool에서 실행 - 채택됨.
- R34 / R32: prosody를 STT 시작부터 child 프로세스에서, 그 자리에서는 beside 스레드로 실행 - 채택됨.
- R136: voice-quality block을 스레드로 나누기 - walk에 대해서는 거절 사유(Python, GIL)가 그대로 유효하다. formant만 따로 떼는 VQP-08은 새 각도다.
- R136 / R34: 60 s 미만 오디오에 child 쓰기 - 측정이 0.34 s/분 수준이어서 RAM +108 MB와 시작 비용을 정당화하지 못한다. 임계 60 s는 유지한다.
- R37: thread switch interval 1 ms - 거절 사유 유효.
- R93: praat-parselmouth(GPL), librosa 등 외부 구현 - 라이선스로 제외.
- walk를 numba / Cython으로 옮기기 - 새 의존성과 Windows 빌드 사슬이 필요하고 BLAS dot의 합산 순서를 재현할 보장이 없어 제안하지 않는다.
- Burg 분모 점화식, companion 대신 다른 근 찾기, `_ncc`의 FFT 크기나 float32 경로 - E2/E3이고 formant의 400 Hz, 90 Hz 임계 판정이 뒤집힐 수 있어 제안하지 않는다.
- BLOCK_SEC를 줄이기 - block별 평균 제거와 frame 경계가 바뀌어 동일하지 않다(VQP-09는 block은 그대로 두고 행 묶음만 나눈다).
- 화자별 `analyze_voice`를 여러 child 프로세스로 나누기 - GPU 모드 이득이 없고 child마다 RAM +108 MB여서 메모리 규칙에 걸린다. 제안하지 않는다.
- chain 합을 `np.add.reduceat`로 구하기 - `.sum()`과 결합 순서가 다를 수 있어 VQP-04에서 쓰지 않는다.

**[LXS] 스테이지 간 중복 계산**

- hum 주파수: prosody.py:150-154가 audio_quality의 hum_detected_hz를 재사용한다 (코드에 이미 있음).
- f0_track의 에너지 게이트용 RMS: prosody.py:215가 rms_db=filtered로 넘겨 dsp.py:313의 재계산을 피한다 (이미 채택).
- 라우드니스 / true peak / 클리핑: ingest가 측정해 ctx.extras['levels']로 넘기고 audio_quality.py:126이 받는다 (이미 공유).
- subtract_spans 단일 패스 선형화: base.py:248-278 (2026-11-16 채택).
- interaction의 overlaps_with 전쌍 루프(interaction.py:413-419): R138로 기각(100분에 1 s 미만). 사유가 여전히 유효하고 새 각도가 없다.
- mel_filterbank lru_cache: diarization.py:506 (이미 캐시됨).
- speaker_stt의 _first_index 1회 생성과 near의 numpy 필터: speaker_stt.py:470-473, 480 (이미 반영).
- is_question / is_backchannel: interaction이 ctx.segment_flags에 한 번 기록하고 text_metrics가 _flag로 읽는다 (이미 공유).
- prosody 자식 프로세스와 꼬리 겹침: R34, R37 (채택 / 추가 겹침 기각).
- DiCoW encoder 출력 기억: R67 (화자 마스크 의존으로 기각).
- Whisper 특징 겹침 / np.std 평균 재사용: R70, R91 (이득 없음).
- dc_block(x)의 audio_quality·prosody 중복: 60 s 이상에서는 prosody가 자식 프로세스라 공유 비용(128 KB/s 전송)이 재계산보다 크고, 인라인 경로에서는 4 ms 미만이라 제안하지 않는다.
- 16 kHz 리샘플 5곳: ingest가 16 kHz로 고정하므로 모두 no-op이다 (stt.py:2261, text_metrics.py:877 등).

**[EVI] 오디오 이벤트 · 웃음 · 상호작용 · 주 화자**

- R139: 다음 batch의 feature를 GPU가 도는 동안 CPU에서 계산(`probabilities_many`)은 new6에서 채택되었다.
- R140: 창 10.24 s / hop 2 s / batch 8 / threshold 0.3, AST의 CPU 실행, laughter stride 1, laughter 기본 on은 설정 제약으로 확정되었다. batch 크기 변경은 batch 모양이 바뀌는 E3이고 GPU-bound라 제안하지 않는다.
- R141: AST를 prosody 자리에서 main thread로 먼저 load하는 것은 기각되었다(창이 laya load 옆으로 밀림). EVI-02는 창의 Python 작업까지 laya 시작 전에 끝내는 다른 형태이다.
- R142: AST를 speaker_stt 시작부터 thread에서 돌리는 것은 기각되었다(DiCoW와 GPU 경합, construction race). 그 이유는 여전히 유효하므로 다시 제안하지 않는다.
- R138: `overlaps_with` 전체 쌍 탐색 교체는 '100분에서도 1 s 미만'이라 추진되지 않았다. 그 판단은 GPU 회의에서 유효하므로 EVI-04는 B로 두고 정확한 수정안만 제시한다.
- opt-ast-load: AST 가중치를 `_fastload`로 GPU에 바로 올리는 것은 채택되었다(`audio_events.py:69-71`).
- 겹치는 창 사이의 AST encoder 결과 공유: 창 전체 self-attention이라 정확한 공유가 불가능하다(R58의 pyannote chunk 공유 기각과 같은 이유).
- R37: tail의 겹침을 더 늘리는 일반적 시도는 GIL-bound라 0.3-0.6 s에 그쳤다. EVI-02는 겹치는 쪽의 GIL 사용 자체를 없애는 경우에만 의미가 있다.

**[TXL] 텍스트 라이브러리**

- R33 / opt-tail: Laya load를 prosody 시작의 preload thread로 앞당기는 것은 채택됐다(sentiment.py:55-76).
- R145: laya 밖에서 `laya.load`를 잘라내는 것은 기각 사유(tokenizer의 `from_file`이 GIL 보유)가 그대로다. TXL-01은 자르지 않고 위치만 옮긴다.
- R146: 한 화자의 모든 발화가 `predict_batch` 한 번에 들어가고 rotation 3개가 한 forward를 공유한다(sentiment.py:162-170). 이미 되어 있다.
- R37: tail의 겹침을 더 늘리는 일반 안은 GIL 때문에 0.3-0.6 s 한도라는 결론이 유지된다. TXL-02는 그 한도 안의 항목이다.
- R142: AST load를 DiCoW 옆에 두는 안은 시간만 옮겼다. Laya 모델 전체를 DiCoW 옆에서 load하는 안은 같은 이유와 VRAM 때문에 제안하지 않았다.
- R144: `subtract_spans` 단일 pass는 채택됐다(text_metrics의 rate curve).
- R20: `re._MAXCACHE` 확대는 기각됐다. TXL-03은 자체 pattern을 module 수준에서 compile하는 다른 조치다.
- `_tagger`, `_unidic_tagger`, `thai.segmenter`, `_terminal_run_re`, `_trailing_run_re`는 이미 `@cache`이고 model과 segmenter는 process당 1회만 만들어진다.
- phrase key / context rule / question rule / backchannel key는 이미 `Lexicons._cached`로 instance당 1회만 만든다.
- 영어 hiatus regex 12개를 alternation 하나로 합치는 안은 검토 후 버렸다: 지금은 pattern별 match 수를 더하므로 같은 위치에서 겹치는 match의 합이 달라진다(E3).
- zh에서 `jieba.posseg` 대신 `jieba.cut`을 쓰는 안은 분절이 달라질 수 있어(E3) 버렸다.
- Laya를 화자 구분 없이 한 batch로, 길이순 정렬로, 또는 짧은 파일에서 CPU로 돌리는 안은 batch 구성 / device가 바뀌어 확률의 4째 자리가 달라질 수 있어(E3) 제안하지 않았다.

**[MED] 미디어 · ingest**

- prefetch(pyannote import)를 ingest 안으로 당기는 안: R44(load 스레드 옆에서 ingest 0.16-0.24 -> 0.47-0.51 s), R30, R39로 보아 GIL 경합이 VAD / language ID에서 ingest로 옮겨갈 뿐이라 제안하지 않는다.
- FFmpeg, soxr / librosa로 디코딩이나 resampling을 바꾸는 안: 라이선스로 배제되어 있다 [R93].
- ingest나 meter를 child process로 옮기는 안: 짧은 오디오에서는 child 시작 비용이 이득을 지운다 [R34]. 스레드 안(MED-01, 05, 07)으로 대신한다.
- CPU 스레드를 4개 넘게 쓰는 안: 메모리 대역폭 한계 [R136].
- media.py의 scipy.signal import를 늦추는 안: LevelMeter가 ingest 첫 블록에서 scipy.signal을 쓰므로 이 단위 안에서 정확한 절감이 없다(warm import는 R9, R10에서 기각, lead 14는 열려 있음).
- 영상의 mp3 왕복을 건너뛰고 원본 PCM을 분석하거나 bitrate를 낮추는 안: 제품 결정이고 출력이 바뀐다(E3). 제안하지 않는다.
- DECODE_BLOCK_FRAMES를 키우는 안: LevelMeter의 step 부분합이 바뀌어 loudness가 rounding 수준에서 달라진다(E2). 단독으로는 제안하지 않는다(MED-02의 push_many는 경계를 보존한다).
- resample 전에 mono로 합치거나 채널 상관을 native rate에서 재는 안: 합산 순서와 값이 바뀐다(E2 / E3).
- miniaudio 내장 resampler로 16 kHz를 바로 받는 안: 다른 필터라 출력이 바뀐다(E3).
- _energies의 float64 변환을 (n, 2) 한 번으로 합치는 안: stride 2 dot은 BLAS 합산 순서가 달라 상관 값과 0.98 / -0.5 임계 판정이 바뀔 수 있다(E2).

**[LME] 메모리 · 자료구조 · 직렬화**

- gc.freeze를 STT 시작에 거는 것: R42로 채택됨(1.40 s -> 0.29 s). LME-07과 LME-08은 그 앞 구간과 뒤 구간만 다룬다.
- prosody를 자식 프로세스에서 돌리고 오디오를 pickle 없이 원시 바이트로 보내는 것: R34로 채택됨.
- device_map 로드로 로드당 피크 RAM을 2.8-5.5 GB에서 1.2-2.5 GB로 낮춘 것: R15로 채택됨.
- _fastload의 pinned 버퍼 readinto와 스레드당 파일 핸들 유지: R16, R17로 채택됨.
- 체크포인트의 mmap 또는 page-lock 로딩: R24로 기각됨(전체 매핑이 working set +3.0 GB). 이유가 여전히 유효하다.
- DiCoW의 fp32 -> fp16을 모델 전체로 GPU에서 변환: R21로 기각됨(피크 CUDA 2배).
- Whisper 2클립 스택 beam search의 +1.2 GB(R87)와 Granite 4행(R102): 이 렌즈에서 비용 없이 여유를 만들 방법을 찾지 못했다. LME-06의 최대 134 MB로는 모자란다.
- encode_next의 3.36 GB 누수(R90)와 aligner 수동 패딩 배치의 RAM +25-28 %(R120): 기각된 상태 그대로다.
- pydantic 출력 조립과 model_dump_json: 랩톱 프로파일에서 60분에 ingest, assemble, runner 합계 0.12 s 이하이고 JSON 덤프는 0.011 s(1.31 MB)라 수단이 아니다. model_construct로 검증을 건너뛰는 안은 numpy 스칼라 강제 변환을 잃으므로 제안하지 않는다.
- JSON의 indent=2를 없애 파일을 줄이는 것: 파일 바이트가 바뀌므로 출력 동일성 규칙에 걸려 제안하지 않는다.
- f0, intensity 트랙의 반올림을 np.round로 벡터화: Python round와 반올림 경계에서 다를 수 있어(E2) 제안하지 않고, 대신 LME-10으로 만들지 않는 쪽을 택했다.
- interaction의 overlaps_with 전쌍 비교: R138로 기각됨(100분 회의에서 1 s 미만).

**[DEV] 벤치 · 평가 · 테스트 · A/B 하니스**

- A/B harness, 수용 규칙, 항목별 새 프로세스: R148 채택. 항목 사이에 모델을 유지하는 상주 프로세스는 항목별 peak RAM / CUDA와 cold load 측정을 잃고 프로세스 안 CUDA peak가 실행마다 16-25 MB 떠서 [§1.3] 제안하지 않는다.
- ab_run의 timer가 torch import 뒤에 시작해 import 변화를 숨기는 문제: R9, R149에서 cli_wall.ps1로 대응 (DEV-05는 그 측정을 quick suite 안으로 옮기는 새 각도이다).
- profiler와 timer 도구 (--profile, AB_WRAP, AB_CPROF, stt_phases 등): R149 채택.
- run_asr의 세션 단위 재개: R151 채택 (DEV-03, DEV-17은 그 재개가 만드는 측정 오류와 잘린 줄 문제이다).
- run_asr의 VAD 시간 줄이기: R53에서 추진하지 않음 (오디오 길이에 비례).
- MSI에서 GPU job 두 개 동시 실행 (두 arm 병렬): §1.4에서 배제. A/B 병렬화는 제안하지 않는다.
- 테스트 수정 이력 (test_tfimport의 새 프로세스 비교, test_vad, test_tmimport 등): R150 채택.
- full suite A/B 부재: R152 OPEN (코드 변경이 아니라 실행의 문제이다; DEV-03이 그 실행의 전제 조건이다).
- MSI 전원 계획과 발열: R40, 사용자 설정.
- interaction의 all-pairs overlap, align.py의 2차 항: 다른 unit의 파일이다 (R138).
- 여러 dataset을 한 프로세스에서 돌리는 run_asr 모드: full suite 23개 항목에서 프로세스 시작 + import 약 8 s x 22 = 약 3분 (4시간의 1.2 %)이고 항목별 peak를 잃으므로 버린다.

**[FTS] 파인튜닝 스크립트**

- whisper_eval에서 Whisper encoder나 beam search를 여러 clip으로 batch하기: R87이 encoder batching은 bit-exact인 행이 0이고 2-stack은 +1.2 GB라고 기록했다. 평가는 파이프라인과 같은 숫자를 내야 하므로 그 이유가 그대로 유효하다(단독 프로세스의 CUDA 여유는 open question으로 남긴다).
- whisper_eval의 decode 속도 자체: stt_models.Whisper(파이프라인 decoder)를 그대로 쓰므로 campaign의 채택 항목(CUDA graph, fastload 등)을 그대로 물려받는다. R151이 bench를 arm new 코드로 옮긴 것과 같은 맥락이다.
- temperature fallback 시도를 줄여 평가를 빠르게 하기: R116 (실패한 시도도 채택될 수 있어 출력이 바뀐다).
- 평가용 Whisper를 sdpa로 돌리기: R85 (text와 word time이 바뀐다). whisper_eval은 파이프라인과 같은 eager 구성을 유지해야 한다.
- ECAPA 창을 padding해서 batch하기: R63 (reflect padding이 batch의 0을 본다). ecapa_embed, ecapa_finetune.score, accent_calibrate는 이미 길이별 정확 batch(padding 없음)를 쓴다.
- ECAPA 평가에 cuDNN autotuner나 channels_last 쓰기: R58, R59 (느려지거나 2e-6 수준으로만 같다). 길이가 38종까지 나오는 dev 평가에는 더 불리하다.
- peft, faster-whisper, CTranslate2 등 외부 구현으로 바꾸기: R93 (라이선스 또는 pinning). lora.py는 의도적으로 의존성이 없는 구현이다.
- 가중치 load를 memory map이나 다른 chunk 크기로 하기: R24, R17. 학습 시작 때 한 번뿐인 load라서 대상이 아니다.
- metrics.bootstrap_rate_ci와 paired_rate_difference_ci의 vectorize: 이미 (n_boot, N) 한 번의 추출로 구현되어 있다(metrics.py 216-251).

**[LOS] OS · 하드웨어 · 런타임 설정**

- 전원 구성표 변경(R40): 사용자 설정이라 그대로 둔다. 최대 프로세서 상태를 낮춰 CPU 열을 줄이는 변형은 GIL에 묶인 front 14.26 s를 느리게 하므로 '어느 항목도 느려지지 않는다'를 어긴다.
- 스레드 전환 간격 1 ms(R37)와 타이머 해상도: Windows의 기본 15.6 ms 타이머는 GIL 강제 전환의 5 ms 대기에만 영향을 준다. GIL에 묶인 구간은 순서만 섞이며(R10) src에 sleep 폴링이 없다(grep: diarization.py:112의 lock timeout, _child_stage.py:109의 wait(5)뿐). 이득을 기대할 근거가 없다.
- Silero의 intra-op 2 / 4스레드(R51): 기각 그대로다. GPU 모드에서 그 뒤의 CPU torch 연산(pyannote fbank 0.36-0.39 s[R61], Whisper feature 0.2 s[R70])에 스레드를 되돌리는 것은 GEMM 합산 순서가 바뀌는 E2이고 이득이 0.3 s 이하라 제안하지 않는다.
- 시리즈 첫 실행의 diarization +3 s: cuDNN / cuBLAS 초기화가 아니라 pyannote import와 load를 기다리는 시간이다(레지스트리 1.3, r17c#7). 워밍업 스레드는 제안하지 않는다.
- cuDNN autotuner와 channels_last(R58, R59), 새 batch 모양의 비용(R57): 기각 그대로다.
- CPU 스레드 4개 초과(R136), VAD 워커 6개(R48): MSI에서 이득이 없었다. `dsp.cpu_threads()`의 상한 4는 유지한다.
- CLI 시작 시 warm import(R9, R10)와 front에서의 동시 import(R4, R6): 기각 그대로다.
- mmap / cudaHostRegister 가중치 load(R24), `_fastload` chunk 크기(R17): 기각 그대로다.
- prosody 자식의 BELOW_NORMAL 우선순위(R34 채택): 논리 CPU 12개에서 메인과 다투지 않는다. 변경을 제안하지 않는다.
- 두 GPU 작업 동시 실행(레지스트리 1.4): 이미 금지 규칙이다. LOS-01의 사전 점검이 이를 자동으로 잡는다.
- unchecked-hash .pyc: `SourceLoader.get_code`는 .pyc 종류를 보기 전에 소스를 stat하므로 stat이 줄지 않는다. 제안하지 않는다.
- `python -O`: assert(_child_stage.py:69, 86; prosody.py:144)와 라이브러리의 `__debug__` 분기가 사라져 동작이 바뀐다. 허용할 수 없다.
- `CUDA_MODULE_LOADING=EAGER`: 컨텍스트 생성이 길어지고 VRAM을 더 쓴다. 6 GB 카드에서는 제안하지 않는다.
- 진행 표시줄과 로그 억제: cli.py:80-81이 이미 `HF_HUB_DISABLE_PROGRESS_BARS`와 `TRANSFORMERS_VERBOSITY`를 정한다.
- 임시 mp3와 동기화 묶음의 위치: ingest.py:51과 analyze_on_msi.ps1:51이 %TEMP%를 쓴다. OneDrive 밖이므로 바꿀 것이 없다.
- prosody 풀과 BLAS 스레드의 과다 구독: 노트북 프로파일의 BLAS 호출은 작고 많다(`_sinc_peak` 17,889회 1.57 s, 묶음 eigvals 717회 2.85 s). OpenBLAS의 다중 스레드 문턱을 넘지 않을 것으로 보아 제안하지 않는다(추정).

## 부록 C. 분석가별 정독 범위 (커버리지)

- **[SPK]** speaker_stt.py 1-49 모듈 docstring (단계 설계와 교체 규칙); speaker_stt.py 89-101 speaker_changes_per_min; speaker_stt.py 104-126 activity, stno_mask; speaker_stt.py 129-163 speaker_windows, _window; speaker_stt.py 169-202 word_key, _first_index, _nearest; speaker_stt.py 205-263 join_letters, borrow_format, capitalize_first; speaker_stt.py 269-359 class Dicow (load, transcribe_speaker(s), _masks, _encode_many, _fddt); speaker_stt.py 362-388 _weights_file, fddt_weights; speaker_stt.py 394-517 class SpeakerStt (__call__, _load, _transcribe); speaker_stt.py 520-596 _Window, _decode_windows, _decode_batch, _label, _words, _diarized, _inside; align.py 1-33 모듈 docstring (규칙 0-4); align.py 57-85 Align.__call__; align.py 91-188 _overlap, _gap, _covered_sec, _overlap_by_speaker, _top_speakers, _best_match, speaker_by_overlap, nearest_speaker, _speech_shares, _cover_ratio; align.py 194-243 _assign_words, _break_tie, _majority_speaker; align.py 249-293 _runs, _absorb_short_runs, _absorbing_speaker; align.py 299-360 _run_text, _split_by_speaker, _wordless_speaker, align_segments; stt_models.py 1612-1687 Whisper.transcribe_many, _finish; stt_models.py 1703-1801 _features, _cpu_features, _features_ahead, _take_ahead, _encode, forget_encoding, _encode_many; stt_models.py 1932-2001 _score, _head_weights; stt_models.py 2024-2047 decode_with_fallback; stt_models.py 102-148, 198-205 _pretrained_kwargs, _from_pretrained, _trim_cuda_cache; stt.py 1150-1180 _align_untimed (앞부분), 1848-1860 split_long_region, 1924-1934 _quietest_time, 2000-2026 split_timed_segment, 2238-2265 _clip, _empty_cuda_cache, _to_stt_rate, 2364-2385 snap_to_speech; base.py 35-77 DiarSegment, SttWord, SttSegment; 237-245 union_spans; runner.py 1-10, 88-150 (_AHEAD, _BESIDE, _LOAD_AT, _IN_CHILD); _dtypelock.py 전체; config.py 100-147 TargetSpeakerConfig; prior_art.md 569-591 (R124-R132, 4.16), 649-783 (섹션 5, 6); laptop_profile.md 전체
- **[STB]** stt.py 1-273: module docstring, 상수, `_WHISPER_LANGS`; stt.py 278-339: `Route`, `resolve_routes`, `_tier_route`; stt.py 344-465: `Chunk`, `_Piece`, `_Job`, `SuspectTranscript`, `ForeignScript`, `MixedChunk`, `_Pass`; stt.py 467-570: `Stt.__init__`, `prefetch`, `__call__`; stt.py 574-664: `Stt._run_routes`; stt.py 666-719: `_keep_repeated`, `_pass_on`, `_decode`; stt.py 721-816: `_redecode_sparse`, `_accept`; stt.py 818-867: `_model`, `_load`, `_release_idle`, `_release`; stt.py 871-989: `_detect_unknown`; stt.py 993-1084: `_whisper_chunk`; stt.py 1088-1148: `_llm_parts`, `_llm_chunk`; stt.py 1150-1255: `_align_untimed`, `_warn_untimed`, `_align_one`; stt.py 1257-1386: `_check_labels`, `_redecode_minority`, `_accept_timed`, `_relabel_spans`; stt.py 1390-1461: `_report_models`, `_report_coverage`, `_fill_language`; stt.py 1467-1648: `plan_chunks`, `coalesce_chunks`, `split_borrowed`, `_own_evidence`, `evidence_overlap`, `_pool_heard`, `_languages_agree`; stt.py 1650-1845: `piece_posterior`, `_catch_all`, `_doubts_span`, `_span_choice`, `combine_opinions`, `file_posterior`, `with_prior`, `_geometric_pool`, `_speaker_at`, `_inherit_posteriors`, `_keep_encoding`, `candidate_routes`; stt.py 1848-1948: `split_long_region`, `sparse_parts`, `sparse_holes`, `_chunk_rate`, `transcript_units`, `_quietest_time`, `span_language`; stt.py 1957-2026: `minority_runs`, `split_timed_segment`; stt.py 2032-2235: `whisper_language`, `forced_language_veto`, `alternative_language`, `distinctive_function_words`, `_words_by_language`, `relabel_spans`, `text_language`, `_batch_size`, `_decode_ahead`; stt.py 2238-2424: `_clip`, `_empty_cuda_cache`, `_to_stt_rate`, `_whisper_decode`, `_digit_route`, `_foreign_script`, `_whisper_parts`, `_whisper_segments`, `snap_to_speech`, `carry_confidence`; text/numbers.py 1-494: 전체 (`digit_groups`, `_run_groups`, `to_digits`, `ja_digit_spans`, `ja_digit_groups`, `gl_digit_groups`, `foreign_letters`); config.py 54-97, 150-309: `SttTier`, `_default_tiers`, `SttConfig`의 모든 field; stt_models.py 발췌: 55-70 (언어 집합), 1023-1087 (`strip_whisper_fillers`, `whisper_digits`), 1582-1610 (`detect_language`, `transcribe`), 1642-1687 (`_finish`), 1720-1812 (`_features_ahead`, `_encode`, `kept_encoding`, `seed_encoding`, `_language_probs`), 2004-2021, 2401-2444; 보조 발췌: pipeline/base.py 29-77, 237-245; text/lexicons.py 124-163; text/tokenize.py 321-328, 400-428; language_id.py 53-56; speaker_stt.py 456-495; prior_art.md 443-457, 541-567, 649-783
- **[LCP]** pipeline/runner.py:1-334 (run, _run_order, _Beside, _preloads, _start_children, _from_child, _freeze_gc); pipeline/base.py:1-286 (FRONT_LOADS, Context 와 span helper, union_spans, subtract_spans); _child_stage.py:1-183 (Child, start, apply, main); cli.py:1-125 (analyze, _quiet_libraries); pipeline/__init__.py:1-4, pipeline/stages/__init__.py:1-36, audioanalizer/__init__.py:1-13; stages/diarization.py:60-286 (_Prefetch, prefetch, ahead, __call__, _load_pyannote, _tf32_off, _prefetch_key); stages/stt.py:466-615, 836-871 (prefetch, __call__, _run_routes 앞부분, _load, _release); stages/speaker_stt.py:398-458 (__call__, _load); stages/prosody.py:70-254 (child_worth, __call__, _whole_file_tracks, _piece_measures); stages/text_metrics.py:330-449 (preload, _run, _accent) 와 _accent_calibrated 전체 사용처; text/sentiment.py:30-139, 196-265 (preload, settle, _agent, _guard_construction); stages/audio_events.py:1-200 (AstTagger, AudioEventsStage); stages/audio_quality.py:116-175, stages/language_id.py:68-127, stages/ingest.py:1-132; stages/align.py:85-134, stages/interaction.py:376-437, dsp.py:56-97 (cpu_threads, run_blocks); configs/model_free.yaml:1-18; prior_art.md 3.2, 3.3, 3.6절, R1-R43, 5절, 6절; laptop_profile.md 전체
- **[STA]** stt.py 모듈 docstring과 상수 (1-272); Route, resolve_routes, _tier_route (278-338); Chunk, _Piece, _Job, 예외 클래스, _Pass (344-464); Stt.__init__, prefetch, __call__ (467-570); Stt._run_routes, _keep_repeated, _pass_on, _decode (574-719); Stt._redecode_sparse, _accept (721-816); Stt._model, _load, _release_idle, _release (818-867); Stt._detect_unknown (871-989); Stt._whisper_chunk (993-1084); Stt._llm_parts, _llm_chunk (1088-1148); Stt._align_untimed, _warn_untimed, _align_one (1150-1255); Stt._check_labels, _redecode_minority, _accept_timed, _relabel_spans (1257-1386); Stt._report_models, _report_coverage, _fill_language (1390-1461); plan_chunks, coalesce_chunks, split_borrowed 및 evidence 도우미 (1467-1647); piece_posterior, _catch_all, _doubts_span, _span_choice, combine_opinions, file_posterior, with_prior, _geometric_pool (1650-1783); _speaker_at, _inherit_posteriors, _keep_encoding, candidate_routes (1786-1845); split_long_region, sparse_parts, sparse_holes, _chunk_rate, transcript_units, _quietest_time, span_language (1848-1948); minority_runs, split_timed_segment (1957-2026); whisper_language, forced_language_veto, alternative_language, distinctive_function_words, _words_by_language, relabel_spans, text_language (2032-2183); _batch_size, _decode_ahead, _clip, _to_stt_rate, _whisper_decode, _whisper_parts, _whisper_segments, snap_to_speech, carry_confidence (2200-2424); stt_models.py 일부: Whisper 클래스 docstring과 __init__ (1455-1526), detect_language, transcribe, transcribe_many, _finish (1572-1701), _encode, kept_encoding, seed_encoding, _language_probs (1740-1829), _score (1932-1970), decode_with_fallback (2004-2047), QwenAligner (2300-2347), _GraphDecoding과 GraniteSpeech.transcribe (638-757); speaker_stt.py 일부: word_key부터 capitalize_first (166-261), SpeakerStt.__call__과 _transcribe (394-517); runner.py 일부 (56-205), config.py 일부 (54-133), prior_art.md 443-588행과 649-783행
- **[SMW]** stt_models.py 1-160: module docstring, 상수, `_runtime`, `_load_on_device`, `_from_pretrained`, `_avg_logprob`; stt_models.py 162-282: `_StepLogprobs`, `_trim_cuda_cache`, `_cache_suppress_masks`, `_graph_pool`; stt_models.py 285-685: `_pad_batch`, `_GraphStep`, `_GraphGreedy`, `_GraphDecoding` (읽음, 다른 unit의 lens); stt_models.py 687-970: `GraniteSpeech`, `QwenAsr`, `qwen_language_code` (읽음, 다른 unit의 lens); stt_models.py 973-1100: Whisper 상수, `WhisperWord`, `WhisperTranscript`, `WHISPER_FILLERS`, `strip_whisper_fillers`, `whisper_digits`, `WhisperScore`; stt_models.py 1103-1145: `_torch`, `_feature_pool`, `WHISPER_SAMPLE_SEED`, `_seeded`; stt_models.py 1148-1209: `_reorder_self_attention`, `_cross_attention`; stt_models.py 1212-1348: `_WhisperStep` (`__init__`, `begin`, `set_written`, `_reorder_parts`, `reorder`, `_reset_mask`, `_capture`, `replay`); stt_models.py 1351-1452: `_WhisperGraph` (`usable`, `active`, `static_cache`, `replayed`, `cross_for`); stt_models.py 1455-1640: `Whisper` (`__init__`, `_whisper_graph`, `set_sdpa`, `_eager`, `load`, `detect_language`, `transcribe`, `transcribe_many`); stt_models.py 1642-1830: `_finish`, `_median_device`, `_decode`, `_features`, `_cpu_features`, `_features_ahead`, `_take_ahead`, `_encode`, `forget_encoding`, `kept_encoding`, `seed_encoding`, `_encode_many`, `_language_probs`, `_prompt`, `_generate`; stt_models.py 1831-2001: `_generate_many`, `_text_tokens`, `_timestamped_tokens`, `_segment_text_tokens`, `_score`, `_head_weights`; stt_models.py 2004-2047: `compression_ratio`, `transcript_problem`, `decode_with_fallback`; stt_models.py 2057-2295: `median_filter`, `_median_filter_torch`, `dtw`, `split_to_word_tokens`, `_split_on_unicode`, `align_words`, `_merge_punctuations`; stt_models.py 2300-2444: `QwenAligner`, `japanese_units`, `merge_into_units`, `words_from_alignment`, `_find_item`, `_owner_start` (읽음, 다른 unit의 lens); speaker_stt.py 266-359: `Dicow` (`load`, `transcribe_speaker(s)`, `_masks`, `_encode_many`, `_fddt`); 402-580: `SpeakerStt.__call__`, `_load`, `_transcribe`, `_decode_windows`, `_decode_batch`; stt.py 826-921, 972-1007, 1096-1135, 2196-2285: `_load`, `_release`, `_detect_unknown`의 앞부분, `_whisper_chunk`의 앞부분, `_batch_size`, `_decode_ahead`, `_whisper_decode` (호출 지점 확인용); config.py 133-144, 217, 232-249, 289: DiCoW와 Whisper의 기본값 (beam 1 / 5, batch 8, sdpa, graph_decode, keywords 빈 목록, word_timestamps); prior_art.md 443-503, 549-553, 569-587, 649-783: R67-R95, R115-R117, R124-R132, 기각 목록, open lead
- **[VAD]** src/audioanalizer/pipeline/stages/vad.py: 모듈 docstring과 상수 1-58; vad.py: Vad.__call__ 69-93, Vad._load_silero 95-101; vad.py: silero_regions 107-144; vad.py: _silero_spans 147-161, _one_call_probs 164-191; vad.py: _rescan_gaps 194-210; vad.py: frame_rms_db 218-235, noise_floor_db 238-264, _run_lengths 267-270; vad.py: energy_vad 273-344; src/audioanalizer/_silero_batch.py: docstring 1-37, 상수와 전역 46-67; _silero_batch.py: _pool 70-81, _steps 84-90, _scripted_steps 93-97; _silero_batch.py: SileroBatch.__init__ 104-121, probs 123-127, _probs 129-146, _queue 148-155, _front 157-168, _decode 170-178; _silero_batch.py: batched 181-206; src/audioanalizer/pipeline/stages/ingest.py 1-131 (전체); src/audioanalizer/pipeline/runner.py 254-313 (stage loop), prefetch와 _BESIDE 관련 행은 grep으로 확인; src/audioanalizer/dsp.py: cpu_threads 69-76, run_blocks 79-91; src/audioanalizer/config.py: VadConfig 339-349; tests/test_vad.py 388-471 (batched 경로의 동치 test); src/audioanalizer/media.py: 함수 목록과 decode, StreamResampler 위치만 grep으로 확인(본문은 읽지 않음); prior_art.md: 4.5절(R45-R54), 5절, 6절; laptop_profile.md 전체
- **[SML]** stt_models.py 전체 1-2444 통독; _load_on_device / _from_pretrained (106-148); _avg_logprob, _StepLogprobs, _trim_cuda_cache (151-205); _cache_suppress_masks, _graph_pool, _processors, _eos_ids (208-297); _pad_batch, _prompt_mask (300-330); _GraphStep: __init__, step closure, load, begin_rows, load_row, fill_spare (333-433); _GraphGreedy: ALIGN, ROW_BUDGET, _position_bytes, _row_cap, next_group, _step, decode, decode_rows, _decode_group, _rows (436-635); _GraphDecoding: batch_ahead, _greedy_decoder, _greedy_failed (638-684); GraniteSpeech: load, prompt, _inputs, transcribe, transcribe_many (687-831); QwenAsr: load, _inputs, _result, transcribe, transcribe_many; qwen_language_code (834-970); Whisper 부분 (973-2295): 통독만, lens 밖 (load 1555-1569와 _language_probs 1803-1812만 자세히); QwenAligner.load / align (2300-2346); japanese_units, merge_into_units, _subsequence_end, words_from_alignment, _find_item, _owner_start (2349-2444); _fastload.py 전체 1-326 (engaged, _Load, _install, _header, _File, _Slice, _thread_buffers, _read); _dtypelock.py 전체 1-104; stt.py 발췌: _load 839-852, _release 854-867, _align_untimed 1150-1202, _align_one 1230-1255, _llm_parts 1088-1104, _batch_size / _decode_ahead 2200-2228, _empty_cuda_cache 2244-2248; config.py 발췌: unload_between_tiers 211, aligner 213-214, llm_max_new_tokens 222, llm_batch 232, graph_decode 237; prior_art.md: 5절, 6절, 4.2, 4.11-4.14
- **[LGP]** pipeline/runner.py:30-334 (run, _freeze_gc, _free_memory, _AHEAD, _BESIDE, _LOAD_AT, _IN_CHILD, _Beside); pipeline/stages/stt.py:470-674 (Stt.__init__, prefetch, __call__, _run_routes); pipeline/stages/stt.py:790-1001 (_accept, _model, _load, _release_idle, _release, _detect_unknown, _whisper_chunk 도입부); pipeline/stages/stt.py:1160-1209 (_align_untimed의 aligner load와 release); pipeline/stages/stt.py:1287-1357 (_redecode_minority); pipeline/stages/stt.py:2215-2265 (_decode_ahead, _clip, _empty_cuda_cache, _to_stt_rate); pipeline/stages/stt_models.py:96-205 (_load_on_device, _from_pretrained, _StepLogprobs, _trim_cuda_cache); pipeline/stages/stt_models.py:1548-1642 (Whisper.load, detect_language, transcribe, transcribe_many); pipeline/stages/speaker_stt.py:278-339 (Dicow.load, _masks), 395-474 (SpeakerStt.__call__, _load); pipeline/stages/audio_events.py:50-200 (AstTagger, AudioEventsStage); pipeline/stages/language_id.py:50-239 (LanguageId, _classify, _posterior); pipeline/stages/diarization.py:62-520 (Diarization.prefetch, ahead, _load_pyannote, _tf32_off, _load_pyannote_pipeline, _embeddings_per_chunk, _run_pyannote), 800-822; pipeline/stages/vad.py:60-159 (Vad, silero_regions); text/sentiment.py:40-269 (preload, settle, analyze, _agent, _guard_construction); pipeline/stages/text_metrics.py:780-918 (_load_accent_classifier, _accent_windows, _accent_posteriors); ecapa.py:1262-1391 (EcapaClassifier, load_from_snapshot); src 전체 grep: empty_cache, gc.collect, from_pretrained, inference_mode, allow_tf32, set_num_threads(0건), pin_memory, non_blocking, .cpu(), .to(), resample_poly, _trim_cuda_cache; prior_art.md: 3.5-3.7절, 4.2절(R15-R29), R31, R42, 4.9-4.12절(R67-R111), R117-R118, 5절, 6절
- **[DIA]** diarization.py 1-70: 모듈 docstring과 simple backend 상수; diarization.py 73-81: _Prefetch; diarization.py 84-131: Diarization.__init__, prefetch; diarization.py 133-143: Diarization.ahead; diarization.py 145-196: Diarization.__call__; diarization.py 200-222: _run_pyannote_or_retry; diarization.py 224-259: _load_pyannote; diarization.py 262-284: _tf32_off, _prefetch_key; diarization.py 287-334: _load_pyannote_pipeline; diarization.py 337-351: _install_embeddings_per_chunk; diarization.py 354-418: _embeddings_per_chunk; diarization.py 421-442: _prepare_pyannote, _pyannote_version; diarization.py 445-476: _run_pyannote; diarization.py 482-492: relabel_by_first_appearance; diarization.py 498-535: _hz_to_mel, _mel_to_hz, mel_filterbank, _dct_matrix; diarization.py 538-599: mfcc, estimate_f0_hz; diarization.py 602-640: _windows_for_region, _window_features; diarization.py 643-726: separation_dprime, _prob_separated, _Cut, _evaluate_cut, SpeakerCount, choose_speaker_count; diarization.py 729-815: _mode_filter_labels, simple_diarization; diarization.py 818-822: _empty_cuda_cache; _tmimport.py 1-102: 전체 (enabled, patch, _Finder, install); config.py 312-336: DiarizationConfig; pipeline/base.py 20-38, 100-120, 160-216, 237-257: FRONT_LOADS, SpeechRegion, DiarSegment, Context의 diarization 필드와 speaker_ids / overlap_spans / speaker_spans, union_spans, subtract_spans 머리; pipeline/runner.py 88-120(grep), 247-334: _start_prefetches, _AHEAD, run; 뒤 stage의 diar_segments 소비 지점(grep과 부분 읽기): align.py 91-116, audio_events.py 239-246, speaker_stt.py 89-113, 590-596, interaction.py 86-139, 236-250, 532-546, assemble.py 60-71, 124-179; dsp.py 66-92: cpu_threads, run_blocks; tests: test_diarization_pyannote.py와 test_diarization_simple.py의 test 이름, test_speed_equivalence.py 169-185; 등록부: 5장과 6장(649-783), 4.7(R57-R62), 4.1(R1-R14), R28-R32, R39; laptop_profile.md 전체
- **[ECA]** src/audioanalizer/ecapa.py 1-1404 전체: hparams 파서(135-343), LabelEncoder(349-412), resolve_snapshot / _scan_cache(418-470), STFT / spectral_magnitude / Filterbank / Fbank(476-637), make_padding_mask / InputNormalization(640-702), length_to_mask / get_padding_elem / Conv1d / BatchNorm1d / Linear / Softmax / _Sequential(708-854), TDNNBlock / Res2NetBlock / SEBlock / AttentiveStatisticsPooling / SERes2NetBlock / ECAPA_TDNN(860-1138), CosineClassifier / XvectorClassifier(1141-1195), build_modules / _build / _load_state / EcapaClassifier / load_from_snapshot / read_calibration / load_classifier(1201-1404); src/audioanalizer/pipeline/stages/language_id.py 1-345 전체: LanguageId(70-142), _classify(150-183), _label_codes / _posterior / _windows / _as_probability(190-244), smooth_labels / _runs(250-292), build_language_info / _summary(295-345); src/audioanalizer/pipeline/stages/text_metrics.py: TextMetrics.__init__ / preload / _run / _accent / _accent_classifier(340-477), accent_model_for / _note_accent_model / _load_accent_classifier / _accent_windows / _resample_16k / _accent_posteriors / _to_numpy(816-918); src/audioanalizer/pipeline/runner.py 84-213: _start_prefetches, _AHEAD / _run_order, _BESIDE / _LOAD_AT / _IN_CHILD, _Beside, _preloads; src/audioanalizer/pipeline/stages/diarization.py 269-277(TF32 context, Grep 결과만); src/audioanalizer/config.py 352-366, 384-389(LanguageIdConfig, accent 설정); src/audioanalizer/pipeline/base.py 25-49; registry: 1.4절(65-94), R29-R33(355-365), 4.8절 R63-R66(433-441), 5절과 6절(649-783); 읽지 못한 것: _dtypelock.py, stt.py의 language_windows 소비부, accent_calibrate.py, 두 snapshot의 hyperparams.yaml
- **[TXM]** src/audioanalizer/pipeline/stages/text_metrics.py:1-1693 (전체: 모듈 docstring, _Support, _Unit, _Piece, _Run, _Speech, _SpanIndex, TextMetrics.preload/__call__/_run/_accent/_accent_classifier, _units, _spread, _other_floor, _speech, _timed_runs, _untimed_runs, _mark_turn_context, _pauses, _speaker_language, accent_model_for, _accent_windows, _resample_16k, _accent_posteriors, _delivery, _pause_stats, _syllable_rates, _rate_curve, _median_one_syllable_sec, _fillers, _self_corrections, _merged_repairs, _chains, _repeats, _false_starts, _prolongations, _sentences, _clarity, _content, _long_word_ratio, _keyword_idf, _keywords, _language_support, _read_accent_norms, _group_norm, _group_relative); src/audioanalizer/pipeline/base.py:1-286 (Context.overlap_spans/speaker_spans/speaker_pieces/speaker_segments/speaker_words, union_spans, subtract_spans); src/audioanalizer/text/lexicons.py:1-760 (Lexicons, PhraseMatcher, _Rule, _Scan, _QuestionRule, 헬퍼); src/audioanalizer/text/tokenize.py:1-475 (전체); src/audioanalizer/text/syllables.py:1-330 (count_syllables, _count_runs, _latin_run; 330행 이후의 영어/로망스 규칙 본문은 읽지 않음); src/audioanalizer/text/sentiment.py:1-283 (전체); src/audioanalizer/ecapa.py:1296-1405 (EcapaClassifier._batch/encode_batch/classify_batch, load_from_snapshot, load_classifier; 나머지는 정의 목록만); src/audioanalizer/pipeline/stages/interaction.py:376-475 (_transcript_counts, _replies, _is_short_backchannel_text); src/audioanalizer/pipeline/runner.py:258-335 및 _BESIDE/_LOAD_AT/_IN_CHILD/_preloads 정의부; prior_art.md 621-630, 649-783 및 R29/R36/R64 줄; laptop_profile.md 전체
- **[DSP]** src/audioanalizer/dsp.py:1-92 (상수, cpu_threads, run_blocks); src/audioanalizer/dsp.py:97-177 (db, amp_db, is_digital_silence, hz_to_semitones, frame_signal, rms_db_track, ac_level_db_track); src/audioanalizer/dsp.py:183-241 (dc_block, hum_harmonics_hz, notch); src/audioanalizer/dsp.py:247-370 (F0Result, _nan_median_filter, f0_track); src/audioanalizer/dsp.py:376-567 (k_weighting_sos, LoudnessSteps, _frames_to_steps, loudness_steps, _block_loudness, loudness_from_steps, timeline_from_steps); src/audioanalizer/dsp.py:570-609 (true_peak_dbtp, _true_peak_gain_bound); src/audioanalizer/dsp.py:612-778 (Levels, LevelMeter 전체, measure_levels); src/audioanalizer/dsp.py:784-890 (noise_floor, nuclei_threshold_db, syllable_nuclei_frames, syllable_nuclei); src/audioanalizer/dsp.py:896-955 (ema_time_aware, median_mad, robust_z); src/audioanalizer/dsp.py:961-1157 (_psd_window, _welch_block_mean, _welch_sum, welch_psd, welch_psd_pieces, spectral_rolloff_hz, _octave_smooth_db, codec_cliff_hz, effective_bandwidth_hz, spectral_tilt_db_per_octave, _peak_excess_db, hum_frequency_hz); src/audioanalizer/dsp.py:1163-1212 (bool_runs, merge_spans, clipping, mask_from_spans); src/audioanalizer/pipeline/stages/audio_quality.py:1-277 (전체: _dropouts, _pieces, AudioQualityStage.__call__, _speech_and_noise_floor); 호출 지점만: src/audioanalizer/pipeline/stages/prosody.py:140-344, src/audioanalizer/pipeline/stages/ingest.py:40-89, src/audioanalizer/media.py (Grep으로 LevelMeter / dtype 행만); tests/test_dsp.py:152-180, tests/test_speed_equivalence.py:277-370 (기존 guard 확인)
- **[RUN]** src/audioanalizer/pipeline/runner.py:1-334 전체 (_resolve_device 37-49, _free_memory 52-59, _freeze_gc 79-85, _start_prefetches 88-94, _run_order 105-127, _Beside 153-192, _runs_beside 195-200, _preloads 203-212, _start_children 215-225, _from_child 228-235, _check_order 238-244, run 247-334); src/audioanalizer/pipeline/base.py:1-286 전체 (FRONT_LOADS 20-25, dataclass들 28-94, Context 97-234, union_spans 237-245, subtract_spans 248-278, Stage 281-286); src/audioanalizer/config.py:1-582 전체 (_hub_follows_env 21-33, 설정 클래스 13개 45-534, Config.load 536-543, model_free 545-557, apply_env 559-582); src/audioanalizer/cli.py:1-125 전체 (analyze 14-68, _quiet_libraries 71-88, models 96-106, schema 109-121); src/audioanalizer/pipeline/stages/assemble.py:1-220 전체 (build_output 38-60, _speaker 63-89, _transcript 92-121, _timeline 124-139, _bins_overlapped 142-146, fallback들 152-220); src/audioanalizer/schema/output.py:1-586 전체 (pydantic 클래스 47개); src/audioanalizer/_child_stage.py:1-183 전체 (Child 42-113, start 116-121, apply 124-130, main 148-183); src/audioanalizer/pipeline/stages/__init__.py:1-36, src/audioanalizer/pipeline/__init__.py:1-4, src/audioanalizer/__init__.py:1-13; src/audioanalizer/pipeline/stages/diarization.py:95-143 (prefetch, ahead), 160-309 (__call__의 pyannote와 simple 경로, _run_pyannote_or_retry, _load_pyannote, _tf32_off, _prefetch_key, _load_pyannote_pipeline 앞부분); src/audioanalizer/pipeline/stages/prosody.py:100-259 (Prosody 클래스 속성, child_worth, __call__, _whole_file_tracks, _nuclei, _piece_measures); src/audioanalizer/pipeline/stages/text_metrics.py:352-427 (preload, _run, _accent 앞부분)과 헬퍼 호출 지점 649-658, 802-808, 1034-1044; src/audioanalizer/pipeline/stages/stt.py:480-512 (Stt.prefetch), src/audioanalizer/pipeline/stages/ingest.py:28-116, src/audioanalizer/media.py:463-475 (sha256_of); Grep: Context 헬퍼의 모든 호출 지점, 단계별 requires / provides / child_reads / child_writes, diar_segments와 stt_segments의 대입과 변경 지점, ctx.device와 speech_regions 사용처, f0_track_hz / intensity_track_db 사용처(src, tests, bench, scripts), atexit / gc / hashlib 사용처, 모듈 수준 무거운 import, configs/model_free.yaml, pyproject.toml의 의존성과 진입점; registry: prior_art.md 357-386 (4.3), 631-634 (4.21), 649-783 (5, 6절), laptop_profile.md 전체
- **[LDI]** src/audioanalizer/_fastload.py:1-326 전체 (engaged 58-73, _Load 76-126, _cuda_device 129-138, _install 141-166, _header 169-189, _File 192-226, _Slice 236-267, _thread_buffers 270-280, _read 283-326); src/audioanalizer/_pkgmap.py:1-133 전체 (cache_dir 32-37, environment_key 40-69, _load 72-84, _store 87-98, install 101-133); src/audioanalizer/_tfimport.py:1-256 전체 (tree_key 44-63, _encode/_decode 66-106, _load/_store 109-130, _identity 133-141, patch 144-202, _Finder 205-241, install 244-256); src/audioanalizer/_dtypelock.py:1-104 전체; src/audioanalizer/_tmimport.py:1-102 전체; src/audioanalizer/cli.py:1-125 전체 (analyze 14-68, _quiet_libraries 71-88, models 96-106, schema 109-121); src/audioanalizer/__init__.py:1-13 전체; src/audioanalizer/_child_stage.py:1-183 전체 (Child 42-113, start 116-121, apply 124-130, main 148-183); src/audioanalizer/pipeline/runner.py:1-334 전체 (_resolve_device 37-49, _freeze_gc 79-85, _start_prefetches 88-94, _run_order 105-127, _Beside 153-192, _start_children 215-225, _from_child 228-235, run 247-334); src/audioanalizer/pipeline/base.py:1-140 (FRONT_LOADS 20-25, dataclass들, Context 98-140); src/audioanalizer/pipeline/stages/__init__.py:1-36 전체; src/audioanalizer/pipeline/stages/diarization.py:44-349, 418-457 (_Prefetch 73-81, Diarization.prefetch 95-131, ahead 133-143, _load_pyannote 224-259, _tf32_off 262-277, _prefetch_key 280-284, _load_pyannote_pipeline 287-334, _prepare_pyannote 421-436); src/audioanalizer/pipeline/stages/stt_models.py:44-153, 1546-1579 (_load_on_device 114-123, import_whisper 130-132, _from_pretrained 135-148, Whisper.load 1555-1569); grep으로 manual_seed 1138-1144; src/audioanalizer/pipeline/stages/stt.py:480-522 (Stt.prefetch, __call__ 앞부분); src/audioanalizer/pipeline/stages/speaker_stt.py:270-394 (Dicow.load 285-298, _weights_file 362-368, fddt_weights 371-388); src/audioanalizer/ecapa.py:1225-1384 (_load_state 1242-1256, EcapaClassifier 1265-1343, load_from_snapshot 1346-1374); grep으로 상단 torch import 70-74, _HparamsLoader 154, xavier init 1155, _build 1208; src/audioanalizer/text/sentiment.py:36-87, 196-233 (_AGENTS 49, preload 55-76, settle 79-83, _agent 211-233); grep으로 _guard_construction 236-250; src/audioanalizer/config.py:1-70과 grep (PROJECT_ROOT 16, _hub_follows_env 21-33, Config.load 536-543, apply_env 559-582); src/audioanalizer/pipeline/stages/prosody.py: grep (CHILD_MIN_SEC 78-80, child_reads/writes/info 124-127, child_worth 137-141); src/audioanalizer/pipeline/stages/vad.py: grep (_load_silero 95-101, silero_vad 사용 153-160, _silero_batch 180); scripts/second_pc/analyze_on_msi.ps1:1-110 전체; pyproject.toml: grep (dependencies 18-27, accelerate 43, scripts 75-76); configs/model_free.yaml, configs/default.yaml: grep (device, backend 줄); src 전체의 최상위/지연 import grep (torch, scipy, transformers, pyannote, laya, silero_vad, miniaudio, pydantic, typer, yaml, numpy, 패키지 내부 import 그래프), loader 호출 grep, seed/RNG grep, atexit/gc/read-ahead/release grep, class 수 count; prior_art.md: 5장(649-750), 6장(752-782), 3.6절(219-227), 4.1-4.2절 R1-R29(295-355)
- **[VQP]** src/audioanalizer/voice_quality.py 전체 1-611: 상수 41-86, analyze_voice 99-147, _hop/_blocks/_peak/_mean_or_none/_rowdot/_runs 153-185, _sinc_weights/_sinc_peak/_refine_peaks 188-224, _cycle_peaks 227-238, _best_local_max 241-255, _ncc 270-281, _periodicity 284-342, _PeriodStats 348-410, _collect_periods 413-427, _run_marks 430-480, _walk 483-528, _gaussian_window 534-539, _burg_lpc 542-565, _lowest_formants 568-588, _formants 591-611; src/audioanalizer/pipeline/stages/prosody.py 전체 1-450: 상수 59-80, _opt/_bin_slices/_mean 83-103, _Tracks 106-115, Prosody.child_worth 137-141, __call__ 143-180, _whole_file_tracks 184-218, _nuclei 220-234, _piece_measures 238-250, _voice 252-297, _affect 301-365, _peak_envelope 367-374, _local_rate 376-393, _high_arousal 395-433, _f0_timeline 437-450; src/audioanalizer/_child_stage.py 전체 1-183: Child.__init__ 45-65, _send 67-79, result 81-101, close 103-113, start 116-121, apply 124-130, _read/_readinto 133-145, main 148-183; src/audioanalizer/pipeline/runner.py 일부: 1-34, 72-86, 130-150, _Beside 153-192, _runs_beside/_preloads/_start_children/_from_child 195-235, run의 주 루프 257-334; src/audioanalizer/pipeline/base.py 일부: Context 필드 98-113, speaker_ids/duration_sec 168-176, overlap_spans 182-204, speaker_spans 206-212, speaker_pieces 214-223; src/audioanalizer/dsp.py 일부: cpu_threads 69-76, run_blocks 79-92, rms_db_track 146-157, ac_level_db_track 160-177, dc_block 183-203, notch 227-241, mask_from_spans 1201-1212; src/audioanalizer/__init__.py 1-13, src/audioanalizer/pipeline/__init__.py 1-4, src/audioanalizer/pipeline/stages/__init__.py 1-36, 그리고 pipeline 아래 모든 모듈의 최상위 import 목록; prior_art.md 357-386, 593-603, 649-783; laptop_profile.md 전체
- **[LXS]** pipeline/base.py 1-286 (Context 전체, union_spans, subtract_spans); pipeline/stages/prosody.py 136-350 (__call__, _whole_file_tracks, _nuclei, _piece_measures, _voice, _affect 앞부분); pipeline/stages/text_metrics.py 286-545 (_Speech, _SpanIndex, TextMetrics._run, _accent, 헬퍼), 600-689 (_other_floor, _speech, _timed_runs 앞부분), 795-889 (_speaker_language, accent 창, _resample_16k), 920-1176 (_delivery, _pause_stats, _count_in, _syllable_rates, _rate_curve, _median_one_syllable_sec, _fillers), 1436-1469 (_long_word_ratio, _keyword_excluded); pipeline/stages/interaction.py 78-187 (__call__, _Speech), 236-293 (_speech_by_speaker, _merge_runs 앞부분, _attach_segment_ids), 370-545 (_transcript_counts, _replies, topic_boundaries, 헬퍼); pipeline/stages/align.py 86-220 (구간 헬퍼, _assign_words), 340-360 (align_segments); pipeline/stages/assemble.py 30-189 (build_output, _speaker, _transcript, _timeline, fallback); pipeline/stages/audio_quality.py 112-267 (__call__, _speech_and_noise_floor); dsp.py 118-347 (frame_signal, rms_db_track, ac_level_db_track, dc_block, hum_harmonics_hz, notch, f0_track 앞부분); pipeline/stages/diarization.py 505-654 (mel_filterbank, _dct_matrix, mfcc, estimate_f0_hz, _window_features); pipeline/stages/speaker_stt.py 458-507 (_transcribe); pipeline/stages/main_speaker.py 50-111; pipeline/stages/stt.py 500-549 (Stt.__call__ 앞부분); text/syllables.py 180-219 (count_syllables); grep으로만 본 것: _child_stage.py (프로토콜 행), runner.py (_BESIDE, _IN_CHILD), text/lexicons.py·text/tokenize.py (정의 목록과 tokenize 호출 행), stt_models.py (encoder_outputs, _encode, _features 행), audio_events.py (speakers_active, _count_in_turns), 리샘플·FFT·span 호출 전체 목록
- **[EVI]** audio_events.py 1-330 전체: AstTagger(49-105: load, probabilities, probabilities_many, _features), AudioEventsStage(108-179), _dtype_name(182-184), type_columns(187-199), grid(202-208), cell_scores(211-219), events_from_cells(222-236), speakers_active(239-246), turn_speaker(249-256), join_spans(259-270), detect(273-321), _count_in_turns(324-330); laughter.py 1-266 전체: mel_filters(62-70), to_8k(73-79), features(82-120), window_times(123-125), instances(128-154), _net(160-206), convert_checkpoint(209-230), LaughterDetector(233-266); interaction.py 1-564 전체: InteractionStage.__call__(81-167), _Speech(173-198), build_turns(201-233), _speech_by_speaker(236-240), _merge_runs(243-252), _host(255-280), _attach_segment_ids(283-293), _transitions(296-316), _interruptions(319-346), latency_stats(349-358), _TranscriptCounts(364-376), _transcript_counts(379-427), _replies(430-453), _is_short_backchannel_text(456-466), gini(472-477), topic_boundaries(480-505), _bag/_merge/_cos(508-529), _overlap/_length/_intersection_sec(532-550), _empty_conversation(553-564); main_speaker.py 1-166 전체: MainSpeaker.__call__(53-96), _contributions(99-105), _per(108-110), _score_inputs(113-129), raw_score(132-148), _centrality(151-166); runner.py 발췌: 모듈 docstring(1-12), _BESIDE / _LOAD_AT / _IN_CHILD(130-150), _runs_beside와 _preloads와 _start_children(195-225), 주 루프(272-315); config.py 416-477: _default_event_types, AudioEventsConfig; base.py 발췌: DiarSegment(35-38), Turn(81-94), Context의 관련 필드(120-163), speaker_ids(169-170), overlap_spans(182-198), union_spans(237-245), subtract_spans 머리(248-264); tests/test_audio_events.py 1-70, 195-255(가짜 tagger, probabilities_many 동등성 테스트); text_metrics.py 352-370(preload), stt_models.py 102-148(_pretrained_kwargs, _from_pretrained), text/lexicons.py 127-151과 grep으로 본 is_question / is_backchannel_text 머리; prior_art.md 605-620(4.18, 4.19), 649-783(5절, 6절), laptop_profile.md 전체
- **[TXL]** src/audioanalizer/text/tokenize.py:1-474 전체 (_mark_class_body 46-63, pattern 정의 66-100, norm_lang 135-140, script_of 143-177, strip_punct / normalize 180-192, _unidic_tagger / _tagger 198-253, ja_reading 266-273, _segmented 276-283, tokenize 289-306, tokenize_tagged 309-318, sentences / _is_boundary 351-397, sentence_ends 406-428, _strip_end 437-444, ends_with_* 447-468); src/audioanalizer/text/syllables.py:1-466 전체 (표와 regex 55-169, count_syllables 186-198, _count_runs 229-266, _latin_run 293-305, _elided / _english_with_clitics 308-338, _english / _english_rules / _en_silent_e 353-402, _romance / _french / _german 405-466); src/audioanalizer/text/lexicons.py:1-769 전체 (Tok 109-121, Lexicons 124-414, PhraseMatcher 417-451, _Rule 466-496, _Scan 502-646, _QuestionRule 662-705, helper 711-769); src/audioanalizer/text/numbers.py:1-494 전체 (digit_groups / _run_groups / to_digits 146-210, ja 213-339, gl 342-461, replace_spans 464-472, foreign_letters 475-493); src/audioanalizer/text/thai.py:1-141 전체 (ThaiSegmenter 61-119, cluster_boundaries 122-131, segmenter 134-141); src/audioanalizer/text/sentiment.py:1-282 전체 (preload / settle 55-83, availability 86-95, analyze 98-131, _questions / _predict 134-170, _utterance_probs / _label_probs 173-208, _agent / _guard_construction 211-250); 호출부(부분): src/audioanalizer/pipeline/stages/text_metrics.py:196-617, 609-780, 780-839, 920-1479, 1479-1613; 호출부(부분): src/audioanalizer/pipeline/stages/interaction.py:376-475; 호출부(부분): src/audioanalizer/pipeline/stages/stt_models.py:1052-1091, 2340-2363; src/audioanalizer/pipeline/stages/stt.py:1252-1267, 2060-2089, 2286-2307; registry: prior_art.md 621-630(4.20), 649-783(5, 6장); laptop_profile.md 전체; 읽지 않은 것: laya package 내부(.venv), data/lexicons/*.json의 내용, speaker_stt.py, runner.py, models 폴더의 words_th.txt
- **[MED]** media.py 1-66 (모듈 설명, 상수); media.py 69-125 (MediaError, AudioStream, MediaProbe, Downmix, format_label); media.py 131-216 (probe, _family, _probe_miniaudio, _probe_mf, _file_bit_rate, _unsupported); media.py 222-303 (decode, _open_audio, _open_miniaudio, _miniaudio_blocks); media.py 306-370 (StreamResampler: __init__, push, finish, _run); media.py 376-433 (mp3_sample_rate, extract_mp3, _to_int16); media.py 439-487 (downmix, sha256_of, _energies); mediainfo.py 1-50 (sniff); mediainfo.py 56-162 (TagValues, read_tags, ID3: id3v2_size, _syncsafe, _id3_text, id3_tags); mediainfo.py 167-267 (mp4_tags, _walk_mp4, _vorbis_comments, flac_tags, wav_tags); mediainfo.py 273-401 (OggInfo, ogg_info, _MpegHeader, _mpeg_audio_header, mp3_bitrate); winmf.py 1-125 (GUID, codec 표, 상수); winmf.py 129-302 (_vcall, _Com, _PropVariant, _Dlls, _session, _create, _audio_type, _codec_name); winmf.py 308-373 (MfStream, MfInfo, _open_reader, probe); winmf.py 379-523 (AudioReader: __enter__, _configure, _read_current_type, blocks, _samples; downmix_channels); winmf.py 529-646 (VideoSpec, write_audio, _add_audio, _add_video, _write_sample); pipeline/stages/ingest.py 1-131 (Ingest.__call__, _keep_or_warn, _keep); dsp.py 594-778 (_true_peak_gain_bound, Levels, LevelMeter 전체, measure_levels): ingest가 구동하는 부분; dsp.py 444-463, 570-591, 1163-1198 (_frames_to_steps, loudness_steps, true_peak_dbtp, bool_runs, merge_spans, clipping); pipeline/runner.py 88-94, 288-293 (prefetch가 ingest 뒤에 시작하는 지점); tests/test_media.py 138-158 (resampler 동등성 테스트는 atol 1e-6); prior_art.md 387-389 (R44), 649-783 (ruled-out, open leads); laptop_profile.md 1-125
- **[LME]** pipeline/stages/assemble.py 1-220 (build_output, _speaker, _transcript, _timeline, 폴백); schema/output.py 1-586 (전체 모델); pipeline/stages/ingest.py 1-131 (Ingest.__call__, _keep); _fastload.py 1-326 (engaged, _Load, _File, _Slice, _thread_buffers, _read); pipeline/base.py 1-287 (Context, union_spans, subtract_spans); pipeline/runner.py 1-335 (_freeze_gc, _Beside, _start_children, run); _child_stage.py 1-184 (Child, apply, main); pipeline/stages/prosody.py 72-451 (child_reads/child_writes, __call__, _whole_file_tracks, _voice, _affect, _f0_timeline); pipeline/stages/audio_quality.py 112-221 (AudioQualityStage.__call__); media.py 196-488 (decode, StreamResampler, extract_mp3, downmix, sha256_of, _energies); dsp.py 126-250 (frame_signal, rms_db_track, ac_level_db_track, dc_block, notch), 268-343 (f0_track), 398-477 (loudness), 570-749 (true peak, LevelMeter), 944-1040 (welch), 1138-1167 (hum_frequency_hz); pipeline/stages/vad.py 104-203 (silero_regions, _one_call_probs); pipeline/stages/stt.py 836-868 (_load, _release), 1918-1935 (_quietest_time), 2222-2266 (_clip, _empty_cuda_cache, _to_stt_rate); pipeline/stages/speaker_stt.py 398-441 (SpeakerStt.__call__의 로드와 해제); pipeline/stages/diarization.py 425-484 (_run_pyannote); cli.py 20-68 (analyze의 JSON 경로); Grep: float64/astype/concatenate/tolist/copy/extras 전체, empty_cache/gc.collect/freeze 전체, 모듈 수준 캐시와 self._model 계열, overlap_spans/speaker_* 호출처, f0_track_hz 계열 사용처(src, tests); prior_art.md 126-145, 201-218, 325-356, 649-783; laptop_profile.md 전체; 읽지 못한 곳: text/sentiment.py와 laya 내부(LME-02는 registry 수치에 근거한 가설), language_id.py의 _classifier 사용처, audio_events.py, text_metrics.py 본문, stt_models.py 본문, config.py 기본값
- **[DEV]** src/audioanalizer/evaluation/metrics.py 1-251 전체 (Errors, align, word_errors, cp_word_errors, _activity, diarization_errors, merge_word_segments, bootstrap_rate_ci, paired_rate_difference_ci); src/audioanalizer/evaluation/text.py 1-64 전체, evaluation/__init__.py 1-39; bench/run_asr.py 1-333 전체 (load_esb, load_voxpopuli, load_items, load_fleurs, make_config, sessions, join, assign, dump_session, main); bench/score_asr.py 1-180 전체; bench/score_meeting.py 1-152 전체; ops/msi/tests/opt/ab_run.py 1-342 전체 (peak_rss_mb, install_profiler, _watch_children, children_peak_mb, run, main); ops/msi/tests/opt/ab_compare.py 1-214 전체; ops/msi/tests/opt/ab_suite.ps1 1-118 전체, scr_test.ps1 1-25, cli_wall.ps1 1-122, ab_report.ps1 1-22; tests/conftest.py 1-49, tests/synth.py 1-158 전체; tests/test_e2e_model_free.py 1-336, tests/test_child_stage.py 1-206, tests/test_gc_freeze.py 1-119, tests/test_cli.py 1-72, tests/test_evaluation.py 1-161 전체; tests/test_tfimport.py 150-217, tests/test_front_imports.py 1-70, tests/test_diarization_simple.py 1-110, tests/test_prosody.py 136-157, tests/test_score_meeting_window.py 1-47, tests/test_bench_scoring.py 1-60; pyproject.toml 1-90, src/audioanalizer/pipeline/runner.py 73-90, 247-253, 313-321 (grep), src/audioanalizer/config.py 537-567 (grep); tests 전체에 대한 grep: scope=, synth 호출, subprocess, parametrize, run( 호출 수, def test_ 수 (868개 / 47개 파일); prior_art.md 38-64 (§1.2-1.3), 635-647 (§4.22), 649-783 (§5, §6); 읽지 않음: tests/test_stt.py, test_stt_router.py, test_speed_equivalence.py 본문, bench/run_scribe.py, route_sim.py, sep_meeting.py, sep_synth.py, noise.py, fetch.py, stt.py 본문
- **[FTS]** scripts/finetune/whisper_lora.py 1-444 전체: whisper_lang 57-59, read_manifest 62-64, decode_mp3 67-71, Clips 74-97, pack 100-126, WindowSet 129-153, collate 156-165, special_ids 168-172, latest_ckpt 175-178, main 181-440 (save_ckpt 323-340, on_signal 342-349, evaluate 354-369, 학습 루프 380-432); scripts/finetune/whisper_eval.py 1-182 전체: compare 37-54, write_utts 57-65, rescore 68-99, main 102-178; scripts/finetune/lora.py 1-127 전체: LoRALinear 29-45, inject 48-63, lora_modules 66-67, trainable_parameters 70-74, adapter_state / save 77-87, load_into 90-104, merge 107-121, merge_adapter_file 124-127; scripts/finetune/lora_export.py 1-139 전체: load 32-33, main 36-88, check 91-135; scripts/finetune/ecapa_finetune.py 1-487 전체: read_split 83-93, CropSet 96-113, collate 116-119, Batches 122-151, load_full 154-162, main 165-470 (feats / logits / score / embed 259-296, 학습 루프 335-377, test report 388-441, export 443-470), write_new_labels 473-483; scripts/finetune/ecapa_head.py 1-466 전체: accent_labels 118-121, accent_label 124-134, load_split 137-156, targets 159-170, balanced_accuracy 173-175, cluster_bootstrap 178-191, main 194-403, write_markdown 406-432, export 435-462; scripts/finetune/ecapa_embed.py 1-226 전체: decode 56-60, trim 63-73, parse_crops 76-87, cut 90-100, main 103-222; scripts/finetune/cv_prepare.py 1-231 전체: read_tables 56-71, present_clips 77-95, rows 98-99, round_robin 102-119, record 122-127, split_stats 130-132, main 135-227; scripts/finetune/cv_accent_subset.py 1-218 전체: main 54-214 (clips_of 104-107, --eval-from 109-127, label별 분할 129-161, 추출 167-193); scripts/accent_norms.py 1-323 전체: _accent_label 72-75, _label_fn 78-84, spread 87-89, pick_speakers 92-118, speaker_features 121-156, boot_median / boot_diff 159-170, summarise 173-198, norms_table 201-234, _accent_labels 237-240, main 243-317; 추가로 읽은 같은 폴더 파일: scripts/finetune/check_export.py 1-58 전체, scripts/finetune/accent_calibrate.py 1-155 전체, scripts/finetune/number_words.py 154-180 (load_matchers); 교차 확인: src/audioanalizer/pipeline/stages/stt_models.py 1556-1612 (Whisper.load, transcribe), src/audioanalizer/evaluation/metrics.py 41-98과 216-251, src/audioanalizer/ecapa.py 1325-1343과 1395-1404, src/audioanalizer/pipeline/stages/vad.py 67과 95-101, src/audioanalizer/dsp.py 69-76, src/audioanalizer/pipeline/stages/prosody.py 158; prior_art.md 635-783 (4.22, section 5, section 6)과 fine-tune 관련 tag 검색
- **[LOS]** prior_art.md 54-121행(1.3 잡음, 1.4 함정, 2절 환경)과 649-783행(5절 기각 목록, 6절 미해결); README.md 184-211행(MSI에서 분석, 열 수치); scripts/second_pc/analyze_on_msi.ps1 1-110행 전체; scripts/second_pc/enable_ssh_server.ps1 56-67행; src/audioanalizer/config.py 540-582행(model_free, apply_env); src/audioanalizer/_silero_batch.py 1-206행 전체(_pool, SileroBatch, batched); src/audioanalizer/dsp.py 56-105행(cpu_threads, run_blocks); src/audioanalizer/_child_stage.py 1-135행(Child, start, apply, _read 첫머리); src/audioanalizer/pipeline/stages/stt_models.py 186-213행(_trim_cuda_cache); src/audioanalizer/pipeline/runner.py 34-95행(_resolve_device, _free_memory, _freeze_gc, _start_prefetches); src/audioanalizer/pipeline/stages/ingest.py 36-79행(임시 폴더, mp3 추출, decode); src/audioanalizer/_fastload.py 258-326행(_thread_buffers, _read); src/audioanalizer/cli.py 56-125행(출력 쓰기, _quiet_libraries); src/audioanalizer/voice_quality.py 186-211행(_sinc_peak), src/audioanalizer/pipeline/stages/prosody.py 140-169행, src/audioanalizer/pipeline/stages/diarization.py 774-787행; src 전체 grep: 스레드 / 환경 변수 / CUDA 설정, tempfile, torch.backends와 empty_cache, BLAS 연산, silero import, sleep / timeout, ctypes / subprocess, 진행 표시줄, gc와 os.environ, ThreadPoolExecutor / Thread; ops / scripts / bench / tests 아래 .ps1, .py grep: nvidia-smi, clocks, throttle, powercfg, 우선순위, Defender 제외(1건: enable_ssh_server.ps1:66); laptop_profile.md grep: voice_quality와 BLAS 관련 줄; 읽지 않은 것: ops/msi/tests/opt의 ab_run.py, cli_wall.ps1, ab_compare.py, diar_phases.ps1 본문(존재와 grep 0건만 확인), _child_stage.py의 main(), cli.py의 analyze 명령 앞부분
