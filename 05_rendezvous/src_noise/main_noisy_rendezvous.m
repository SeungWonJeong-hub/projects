function main_noisy_rendezvous(varargin)
% main_noisy_rendezvous
% 유한 연소 랑데부에 가속도계(와 잡음)를 넣어 CW 방식과 Lambert 방식을 함께 보는 화면 조작 패널.
% 계산은 evaluate_noisy_finite.m. 버튼 한 번에 4번 계산한다 : {Lambert, CW} × {잡음 없음, 잡음 있음}.
% 두 방식은 같은 난수 시드를 쓴다 → 런당 고정 오차(영점 오차·스케일팩터·표류 시작값)가 같은 "같은 성격의 가속도계".
% 다만 매 샘플 잡음(순간 잡음·표류의 변화)은 연소 길이가 달라 1차 연소부터 서로 다른 값이 된다.
%
% 화면 (모두 시간에 따라 실시간으로 그려진다)
%   위 줄 : LVLH 궤적 (CW 파랑, Lambert 빨강, 실선 = 잡음 있음, 점선 = 잡음 없음) | ECI 궤도 (지구 중심, 궤도면 위에서) — 둘이 같은 크기
%   아래 줄 = 탭 2개 (11/23) : ① 궤도 = LVLH 3D 궤적 | ECI 타겟 둘레 ±40 km 확대 (위 줄과 같은 좌표계끼리 위아래)
%                            ② 가속도계 = 선택한 기동의 속도 비교 | 선택한 기동의 가속도계 100 Hz 측정 | 엔진이 꺼진 동안의 가속도계와 영점 추정
%             두 탭 모두 재생 중에 계속 그려진다 (보이지 않는 탭도 갱신).
%             속도 비교 = 가속도계로 잰 속도 증분 vs 실제 속도 증분 (오른쪽 축 = 차이 mm/s)
%             '보는 기동' 드롭다운이 속도 비교·100 Hz 칸을 함께 바꾼다. 재생 중에는 연소 중인 기동을 자동으로 따라간다.
%             '크게 보기 (새 창)' = 전체 궤적 | 도착 근처 두 칸. 시간에 따른 목표점 거리는 demo_noise_accel 그림 3. (11/20 : 거리·기동별 요약 칸 삭제, ECI 칸 추가)
%             기동 횟수와 상관없이 화면 구성은 같다.
%   11/21 : main_rendezvous(1004 원래 화면)에 있던 것을 옮겨 옴 (임펄스 모드 제외)
%             입력 검사·MCC 자동값(원래 화면 규칙), 궤도주기·초기 상대위치, 결과 탭 ②기동 계획·위치 ③현재 상태,
%             궤적 위 기동 표식(★ 1차·MCC·도착 기준점, × 점화·컷오프), '궤적 보기'의 3D, 명령창 최종 리포트
%
%   main_noisy_rendezvous             화면 열기
%   main_noisy_rendezvous('test')     애니메이션 없이 한 번 실행하고 화면을 noisy_panel_test.png 로 저장 (확인용)
%   main_noisy_rendezvous('testanim') 애니메이션을 짧게(4 s) 재생해 보고 저장 (확인용)
%   main_noisy_rendezvous('test', 4)  기동 횟수를 바꿔 확인 (두 번째 인자 = 기동 횟수)
%   main_noisy_rendezvous('testnoise') 잡음 칸에 값을 넣어 켠 상태로 한 번 실행 (확인용)
%   main_noisy_rendezvous('testview') 위 + '도착 근처' 화면과 '크게 보기' 창을 tempdir 에 저장 (확인용)

testMode = '';
if nargin > 0, testMode = lower(varargin{1}); end
testBurns = [];  if nargin > 1, testBurns = varargin{2}; end
mu = 398600.4418;
cL = [0.85 0.15 0.15];  cC = [0 0.4 0.85];  cP = [0.55 0.25 0.7];  cG = [0 0.6 0];
mCol = {cL, cC};  mName = {'Lambert', 'CW'};  mKey = {'LAM', 'CW'};

fig = uifigure('Name', '우주 랑데부: 가속도계 유한연소 (CW vs Lambert)', 'Position', [10 30 1600 940]);
if isprop(fig, 'Theme'), fig.Theme = 'light'; end

%% ===================== 좌측 제어판 =====================
pnlCtrl = uipanel(fig, 'Title', '임무 제어판', 'Position', [10 10 320 920]);
y = 870;
    function lab(txt, x, w), uilabel(pnlCtrl, 'Text', txt, 'Position', [x y w 20], 'FontWeight', 'bold'); end
lab('1. 타겟 [a(km), e, i, Ω, ω, ν(°)]', 10, 300); y = y - 24;
efTargetCoe = uieditfield(pnlCtrl, 'text', 'Value', '[6878, 0, 45, 0, 0, 0]', 'Position', [10 y 295 24]); y = y - 30;
lab('2. 체이서 [a(km), e, i, Ω, ω, ν(°)]', 10, 300); y = y - 24;
efChaserCoe = uieditfield(pnlCtrl, 'text', 'Value', '[6858, 0, 45, 0, 0, -0.1]', 'Position', [10 y 295 24]); y = y - 30;
lab('3. 1차 기준 시각 [s]', 10, 145); lab('4. TOF [s]', 160, 145); y = y - 24;
efBurn1 = uieditfield(pnlCtrl, 'numeric', 'Value', 500, 'Position', [10 y 140 24], 'ValueChangedFcn', @onTimeChange);
efTOF   = uieditfield(pnlCtrl, 'numeric', 'Value', 2700, 'Position', [160 y 145 24], 'ValueChangedFcn', @onTimeChange); y = y - 30;
lab('5. 종료 시간 [s]', 10, 145); lab('6. 섭동 모델', 160, 145); y = y - 24;
efTotalTime = uieditfield(pnlCtrl, 'numeric', 'Value', 6000, 'Position', [10 y 140 24]);
ddPert = uidropdown(pnlCtrl, 'Items', {'없음 (2체)', 'J2', 'J2~J5'}, 'ItemsData', {'none', 'J2', 'J2~J5'}, 'Value', 'none', 'Position', [160 y 145 24]); y = y - 30;
lab('7. 최대 가속도 [km/s²]', 10, 150); lab('8. 연소 시나리오', 160, 145); y = y - 24;
efAccel = uieditfield(pnlCtrl, 'numeric', 'Value', 0.001, 'Position', [10 y 140 24]);
scenario_items = {'[1] Pre / Pre', '[2] Pre / Centered', '[3] Pre / Post', '[4] Centered / Pre', ...
                  '[5] Centered / Centered', '[6] Centered / Post', '[7] Post / Pre', '[8] Post / Centered', '[9] Post / Post'};
ddScenario = uidropdown(pnlCtrl, 'Items', scenario_items, 'ItemsData', 1:9, 'Value', 5, 'Position', [160 y 145 24]); y = y - 30;
lab('9. 기동 횟수', 10, 145); lab('중간 기동 시각 [s]', 160, 145); y = y - 24;
efImpCount = uieditfield(pnlCtrl, 'numeric', 'Value', 2, 'Limits', [2 Inf], 'RoundFractionalValues', 'on', ...
                         'Position', [10 y 140 24], 'ValueChangedFcn', @onImpOpt);
efMCC = uieditfield(pnlCtrl, 'text', 'Value', '', 'Position', [160 y 145 24]); y = y - 12;

% ---- 잡음 켜기·끄기 ----
% 가속도계는 센서를 고르면 오차가 정해진다 (sensor_params 데이터시트) → 등급만 고른다.
% 추력 크기·방향·타겟은 센서가 정하는 값이 아니라 가정값(★)이므로 1σ 를 직접 넣는다 (체크 = 켬).
% 매 스텝 잡음 밀도(추력 0.5 %/√Hz, 지향 지터 0.5 mrad/√Hz)는 noise_params 기본값 그대로 쓴다.
pnlNoise = uipanel(pnlCtrl, 'Title', '10. 잡음 (가속도계 오차 4가지는 항상 켬)', 'Position', [6 y-244 306 244], 'FontWeight', 'bold');
uilabel(pnlNoise, 'Text', '가속도계', 'Position', [10 196 60 20], 'FontWeight', 'bold');
% 성능 좋은 순 : QA3000 (석영, 1단계 MC 18 m) > LN-200S (60 m) > STIM300 (86 m). 기본값은 LN-200S
ddGrade = uidropdown(pnlNoise, 'Items', {'① QA3000-030 (석영 가속도계)', '② LN-200S (IMU, MEMS 가속도계)', '③ STIM300 (소형 MEMS IMU)'}, 'ItemsData', {'QA3000', 'LN200S', 'STIM300'}, ...
                     'Value', 'LN200S', 'FontSize', 11, 'Position', [70 195 228 22], 'ValueChangedFcn', @(~,~) updateNoiseText());
lblAcc  = uilabel(pnlNoise, 'Text', '', 'Position', [18 158 285 34], 'FontSize', 10, 'FontColor', [0.4 0.4 0.4], 'WordWrap', 'on');
uilabel(pnlNoise, 'Text', '그 밖의 잡음 1σ (★ 가정값, 체크하면 켬)', 'Position', [10 134 290 20], 'FontWeight', 'bold');
np_def = noise_params;   % 칸의 처음 값 = noise_params 기본값 (단계 2~4 몬테카를로와 같은 값)
    function [cb, ef] = noiseRow(txt, val, unit, yy)
        cb = uicheckbox(pnlNoise, 'Text', txt, 'Value', false, 'Position', [18 yy 140 22]);
        ef = uieditfield(pnlNoise, 'numeric', 'Value', val, 'Limits', [0 Inf], 'Position', [160 yy 62 22]);
        uilabel(pnlNoise, 'Text', unit, 'Position', [227 yy 75 22], 'FontSize', 11);
    end
[cbThrust, efThrust] = noiseRow('추력 크기 ★',  np_def.thrust.sf*100, '% (런당)',  108);
[cbDir,    efDir]    = noiseRow('추력 방향 ★',  np_def.dir.mis*1e3,   'mrad/축',   82);
[cbTpos,   efTpos]   = noiseRow('타겟 위치 ★',  np_def.target.sr,     'm/축',      56);
[cbTvel,   efTvel]   = noiseRow('타겟 속도 ★',  np_def.target.sv*100, 'cm/s/축',   30);
uilabel(pnlNoise, 'Text', '난수 시드', 'Position', [10 4 70 22], 'FontWeight', 'bold');
efSeed = uieditfield(pnlNoise, 'numeric', 'Value', 1, 'RoundFractionalValues', 'on', 'Position', [80 4 70 22]);
uibutton(pnlNoise, 'Text', '새 시드', 'Position', [160 4 135 22], 'ButtonPushedFcn', @(~,~) set(efSeed, 'Value', randi(9999)));
y = y - 274;

lab('11. 컷오프 (언제 엔진을 끄나)', 10, 300); y = y - 24;
ddCut = uidropdown(pnlCtrl, 'Items', {'ΔV 누적: 가속도계 적분이 목표 |ΔV|에 닿으면', '내적: 가속도계로 추정한 속도 (1004 기준)', ...
                   '타이머: 계획 연소 시간 (센서 없음)'}, ...
                   'ItemsData', {'dv', 'accel', 'timer'}, 'Value', 'dv', 'Position', [10 y 295 24]); y = y - 30;
lab('12. 속도·가속도계 그래프에 표시할 방법', 10, 300); y = y - 24;
ddShow = uidropdown(pnlCtrl, 'Items', {'Lambert', 'CW'}, 'ItemsData', {1, 2}, 'Value', 1, 'Position', [10 y 140 24], ...
                    'ValueChangedFcn', @(~,~) redrawStatic());
uilabel(pnlCtrl, 'Text', '재생 시간 [s]', 'Position', [160 y 80 24]);
efPlay = uieditfield(pnlCtrl, 'numeric', 'Value', 40, 'Limits', [2 600], 'Position', [245 y 60 24]); y = y - 30;
cbAnim = uicheckbox(pnlCtrl, 'Text', '실시간 재생 (끄면 결과만 바로 표시)', 'Value', true, 'Position', [10 y 295 22]); y = y - 62;
btnRun = uibutton(pnlCtrl, 'push', 'Text', '▶ 실행', 'Position', [10 y 295 54], 'BackgroundColor', [0.1 0.4 0.8], ...
                  'FontColor', 'w', 'FontSize', 14, 'FontWeight', 'bold', 'ButtonPushedFcn', @runSim);
% 궤도 정보 (입력을 바꾸면 바로 갱신, main_rendezvous 의 '궤도주기'·'초기 상대위치')
lblPeriod  = uilabel(pnlCtrl, 'Text', '궤도주기: -', 'Position', [10 y-30 300 20], 'FontSize', 11, 'FontColor', cP);
lblInitial = uilabel(pnlCtrl, 'Text', '초기 상대위치: -', 'Position', [10 y-52 300 20], 'FontSize', 11, 'FontColor', cP);
efTargetCoe.ValueChangedFcn = @(~,~) updatePeriod();
efChaserCoe.ValueChangedFcn = @(~,~) updatePeriod();

%% ===================== 상단 시뮬레이션 결과 =====================
% [위성] = 위성이 직접 재거나 계산해서 지상에 보낼 수 있는 값 (실제 텔레메트리)
% [참값] = 시뮬레이션이라서 알 수 있는 정답·채점용 값 (위성 자신은 모름)
pnlInfo = uipanel(fig, 'Title', '시뮬레이션 결과   —   [위성] 위성이 알고 지상에 보낼 수 있는 값   ·   [참값] 시뮬레이션만 아는 채점용 값 (표의 주황 칸)', 'Position', [340 760 1250 170]);
lblTime   = uilabel(pnlInfo, 'Text', '비행 시간: - 초', 'Position', [10 122 400 22], 'FontSize', 13, 'FontWeight', 'bold');
lblStatus = uilabel(pnlInfo, 'Text', '[위성] 상태: 대기 중...', 'Position', [10 100 400 22], 'FontSize', 12);
lblFixed  = uilabel(pnlInfo, 'Text', '[참값] 이 위성의 가속도계: -', 'Position', [10 78 400 22], 'FontSize', 11, 'FontColor', cP);
lblErrL   = uilabel(pnlInfo, 'Text', '[참값] Lambert 목표점 오차: -', 'Position', [10 50 400 22], 'FontSize', 12, 'FontWeight', 'bold', 'FontColor', cL);
lblErrC   = uilabel(pnlInfo, 'Text', '[참값] CW 목표점 오차: -', 'Position', [10 28 400 22], 'FontSize', 12, 'FontWeight', 'bold', 'FontColor', cC);
lblNote   = uilabel(pnlInfo, 'Text', '', 'Position', [10 4 400 22], 'FontSize', 10, 'FontColor', [0.4 0.4 0.4]);
% 오른쪽 = 탭 3개 : ① 기동별 컷오프 결과  ② 기동 계획·위치  ③ 현재 상태 (재생 중 갱신, main_rendezvous 의 CW/LAM 열)
tg   = uitabgroup(pnlInfo, 'Position', [420 2 824 146]);
tabA = uitab(tg, 'Title', '① 기동별 컷오프 결과');
tabB = uitab(tg, 'Title', '② 기동 계획·위치');
tabC = uitab(tg, 'Title', '③ 현재 상태 (재생 중 갱신)');
tbl = uitable(tabA, 'Position', [1 1 820 118], 'RowName', {}, 'FontSize', 10, ...
    'ColumnName', {'기동', '명령ΔV[m/s]', '계획연소[s]', '실제연소[s]', '컷오프[s]', '정답[s]', ...
                   '컷오프오차[ms]', 'ΔV오차[mm/s]', '영점추정오차[µg]'}, ...
    'ColumnWidth', {60, 88, 76, 76, 78, 78, 100, 96, 116});
addStyle(tbl, uistyle('BackgroundColor', [1 0.9 0.78]), 'column', 6:9);   % 주황 칸 = [참값] (정답·오차), 흰 칸 = [위성]
% 컷오프오차 = 실제 - 정답 [ms],  ΔV오차 = 실제로 쌓인 추력축 ΔV - 명령 [mm/s] (음수 = 덜 밀었다),
% 영점추정오차 = 연소 시작 때 고정한 추정 영점 - 실제 영점 [µg] (음수 = 보정값이 크게 나와 일찍 끈다)
tbl2 = uitable(tabB, 'Position', [1 1 820 118], 'RowName', {}, 'FontSize', 10, ...
    'ColumnName', {'기동', '기준시각[s]', '점화[s]', '컷오프[s]', '명령 ΔV (ECI) [m/s]', '점화 위치 (LVLH) [km]', '종료 위치 (LVLH) [km]'}, ...
    'ColumnWidth', {64, 76, 76, 76, 180, 172, 172});
addStyle(tbl2, uistyle('BackgroundColor', [1 0.9 0.78]), 'column', 6:7);  % 실제 궤적 위의 위치 = [참값]
% 기준시각 = 임펄스 계획의 기동 시각 (1차·MCC·도착), 점화·컷오프 = 실제로 켜고 끈 시각, 명령 ΔV = 위성이 계획한 임펄스 ΔV
stC = makeStateCols(tabC, mCol);   % 왼쪽 Lambert, 오른쪽 CW (보조 함수 : 최상위 반복 변수가 중첩 함수와 섞이지 않게)

%% ===================== 그래프 =====================
% 위 줄 : LVLH 2D 궤적 | ECI 전체.  아래 줄 = 탭 : ① 궤도 (LVLH 3D | ECI ±40 km)  ② 가속도계 (3칸)
pTraj2  = uipanel(fig, 'Position', [340 390 620 336], 'BorderType', 'none', 'BackgroundColor', 'w');
axTraj  = uiaxes(pTraj2, 'Position', [0 0 620 336]);
uilabel(fig, 'Text', '궤적 보기', 'Position', [345 731 60 22], 'FontWeight', 'bold');
ddView  = uidropdown(fig, 'Items', {'전체', '도착 근처', '체이서 따라가기 (±3 km)'}, 'ItemsData', {'all', 'goal', 'follow'}, ...
                     'Value', 'all', 'Position', [405 731 190 22], 'ValueChangedFcn', @(~,~) applyView());
uibutton(fig, 'Text', '크게 보기 (새 창)', 'Position', [605 731 150 22], 'ButtonPushedFcn', @(~,~) popTraj());
axECI   = uiaxes(fig, 'Position', [970 390 620 336]);     % 전체 : 궤도면 수직 방향에서 내려다봄 (궤도가 지구 둘레 고리로)
tgBot   = uitabgroup(fig, 'Position', [340 5 1250 380]);
tabOrb  = uitab(tgBot, 'Title', '① 궤도 : LVLH 3D · ECI 확대');
tabAcc  = uitab(tgBot, 'Title', '② 가속도계 : 속도 비교 · 100 Hz 측정 · 영점 추정');
axTraj3 = uiaxes(tabOrb, 'Position', [0 0 620 350]);       % 위 LVLH 2D 의 바로 아래
axECI2  = uiaxes(tabOrb, 'Position', [630 0 615 350]);     % 위 ECI 의 바로 아래 : 타겟을 따라가며 ±40 km (20 km 차이·전이궤도가 보인다)
axV1    = uiaxes(tabAcc, 'Position', [0 0 420 322]);
axRaw   = uiaxes(tabAcc, 'Position', [430 0 410 350]);
axCoast = uiaxes(tabAcc, 'Position', [850 0 395 350]);
uilabel(tabAcc, 'Text', '보는 기동', 'Position', [5 326 60 22], 'FontWeight', 'bold');
ddBurn  = uidropdown(tabAcc, 'Items', {'연소 1'}, 'ItemsData', 1, 'Value', 1, 'Position', [65 326 110 22], ...
                     'ValueChangedFcn', @(~,~) onPickBurn());
uilabel(tabAcc, 'Text', '← 속도 비교·100 Hz 측정 칸이 함께 바뀜', 'Position', [180 326 240 22], 'FontSize', 10, 'FontColor', [0.4 0.4 0.4]);
resetAxes();

% 창 크기 맞춤 (11/23) : 화면은 1600×940 기준으로 짰다. 노트북(125 % 배율 → 1536×864)에서는 위가 잘렸으므로
% 창 크기에 맞춰 칸을 줄이고 늘린다 (글자 크기는 그대로). 처음 창은 화면에 들어가게 연다.
%   왼쪽 제어판 = 가로·세로 같은 비율.  위 결과 칸(표) = 높이 그대로 위에 붙임 (표 4줄이 다 보이게).
%   그 아래 그래프 영역 = 남은 높이에 맞춰 세로 비율을 따로 잡는다.
LAY0 = [1600 940];
lay = captureLayout(fig, pnlCtrl, pnlInfo);
fig.AutoResizeChildren = 'off';
fig.SizeChangedFcn = @(~,~) applyLayout(fig, lay, LAY0);
scr = get(groot, 'ScreenSize');
fw = min(LAY0(1), scr(3) - 20);  fh = min(LAY0(2), scr(4) - 110);      % 110 = 제목 줄 + 작업 표시줄
fig.Position = [max(1, (scr(3) - fw)/2), max(50, scr(4) - fh - 40), fw, fh];
applyLayout(fig, lay, LAY0);

S = struct();        % 마지막 실행 결과
feeds = {};          % 실시간 그리기용 (선 핸들 + 데이터 + 진행 위치)
velFeed = [];  rawFeed = [];  burnShown = 0;  cutDrawn = false;  manualBurn = false;  hHead = gobjects(1, 2);
hEci = gobjects(2, 3);  hHead3 = gobjects(1, 2);   % hEci 행 1 = 위 ECI 전체, 행 2 = 아래 ECI 확대
evts = struct('h', {}, 't', {}, 'P', {}, 'is3', {});   % 기동 표식 (시각이 되면 나타남)
lastAutoMCC = '';
onImpOpt();  updateNoiseText();  updatePeriod();

if ~isempty(testMode)
    if strcmp(testMode, 'testanim'), cbAnim.Value = true; efPlay.Value = 4; else, cbAnim.Value = false; end
    if ~isempty(testBurns), efImpCount.Value = testBurns; onImpOpt(); end
    if strcmp(testMode, 'testnoise')     % 잡음 칸 확인 : 셋 켜고 값 바꿈, 타겟 속도는 끔
        cbThrust.Value = true; efThrust.Value = 5;  cbDir.Value = true; efDir.Value = 1;
        cbTpos.Value = true;   efTpos.Value = 20;   cbTvel.Value = false;
        npT = makeNoise();
        fprintf('testnoise: thrust %d sf %.4f | dir %d mis %.4g | target %d sr %g sv %g\n', ...
            npT.thrust.on, npT.thrust.sf, npT.dir.on, npT.dir.mis, npT.target.on, npT.target.sr, npT.target.sv);
    end
    runSim();
    drawnow; pause(1);
    exportapp(fig, fullfile(fileparts(mfilename('fullpath')), 'noisy_panel_test.png'));
    if strcmp(testMode, 'testview')
        ddView.Value = 'goal';  applyView();  drawnow;
        exportapp(fig, fullfile(tempdir, 'noisy_panel_goal.png'));
        tgBot.SelectedTab = tabAcc;  tg.SelectedTab = tabC;  drawnow;
        exportapp(fig, fullfile(tempdir, 'noisy_panel_acc.png'));      % 아래 = 가속도계 탭, 결과 = 현재 상태 탭
        tgBot.SelectedTab = tabOrb;  tg.SelectedTab = tabB;  drawnow;
        exportapp(fig, fullfile(tempdir, 'noisy_panel_tabB.png'));
        ddView.Value = 'all';  applyView();  tg.SelectedTab = tabA;
        popTraj();  drawnow;  exportgraphics(gcf, fullfile(tempdir, 'noisy_traj_big.png'), 'Resolution', 110);  close(gcf);
    end
    delete(fig);
end

%% ===================== 콜백 =====================
    function onImpOpt(~, ~)
        % 중간 기동 시각 자동값 = main_rendezvous 와 같은 규칙 (3회 0.5, 4회 0.5·0.75, 5회 이상 등간격 × TOF)
        % 사용자가 넣은 값이 개수·범위가 맞으면 그대로 둔다
        n = round(efImpCount.Value);  efImpCount.Value = n;
        efMCC.Enable = onoff(n > 2);
        switch n
            case 2
                efMCC.Value = '';
            case 3
                if ~staleMCC(1), efMCC.Value = defaultMCC(0.5); end
            case 4
                if ~staleMCC(2), efMCC.Value = defaultMCC([0.5 0.75]); end
            otherwise
                nMCC = n - 2;
                if ~staleMCC(nMCC)
                    fr = (1:nMCC)/(nMCC+1);
                    if fr(end) >= 0.95, fr = linspace(1/(nMCC+1), 18/19, nMCC); end
                    efMCC.Value = defaultMCC(fr);
                end
        end
        btnRun.Text = sprintf('▶ 유한연소 %d회 기동 실행 (CW + Lambert)', n);
    end

    function onTimeChange(~, ~)
        % 1차 시각·TOF 를 바꾸면 : 주기 표시 갱신, MCC 가 자동값 그대로였으면 새 자동값으로
        updatePeriod();
        if strcmp(strtrim(efMCC.Value), strtrim(lastAutoMCC)), efMCC.Value = ''; end
        onImpOpt();
    end

    function ok = staleMCC(nWant)
        % (main_rendezvous 와 같은 이름) 지금 칸의 값이 개수 nWant 이고 범위 안이면 true = 그대로 둔다
        try, f = parseMCC(efMCC.Value); catch, f = []; end
        t1 = efBurn1.Value;
        ok = numel(f) == nWant && all(f > t1 & f < t1 + 0.95*efTOF.Value);
    end

    function str = defaultMCC(fracs)
        str = strjoin(compose('%g', efBurn1.Value + efTOF.Value*fracs), ' ');
        lastAutoMCC = str;
    end

    function updatePeriod()
        try
            ct = parseCoe(efTargetCoe.Value);  cc = parseCoe(efChaserCoe.Value);
            Tt = 2*pi*sqrt(ct(1)^3/mu);  Tc = 2*pi*sqrt(cc(1)^3/mu);
            lblPeriod.Text = sprintf('주기: 타겟 %.1f / 체이서 %.1f s  (TOF %.1f%%)', Tt, Tc, 100*efTOF.Value/Tt);
            d2r = pi/180;
            [rt, vt] = coe_to_rv(ct(1), ct(2), ct(3)*d2r, ct(4)*d2r, ct(5)*d2r, ct(6)*d2r, mu);
            [rc, vc] = coe_to_rv(cc(1), cc(2), cc(3)*d2r, cc(4)*d2r, cc(5)*d2r, cc(6)*d2r, mu);
            rho = eci_to_lvlh(rt, vt, rc, vc);
            lblInitial.Text = sprintf('초기 상대위치 (LVLH): [%.3f, %.3f, %.3f] km', rho);
        catch
            lblPeriod.Text = '궤도주기: - (궤도요소 확인)';  lblInitial.Text = '초기 상대위치: -';
        end
    end

    function updateNoiseText()
        P = sensor_params(ddGrade.Value);  g = 9.80665;
        lblAcc.Text = sprintf('1σ: 영점 %.0f µg · 표류 %.0f µg (%.0f s) · 스케일 %.0f ppm · 잡음 %.1f µg/√Hz', ...
            P.sb0/g*1e6, P.B/g*1e6, P.T_B, P.k_sf*1e6, P.VRW/g*1e6);
    end

    function np = makeNoise()
        % 가속도계 오차 4가지(영점 오차·영점 표류·스케일팩터·순간 잡음)는 실제 센서에 늘 있으므로 항상 켠다.
        % 하나씩 켠 비교는 00_설명.md 에 기록. 추력·방향·타겟은 체크로 켜고, 1σ 는 칸의 값을 쓴다.
        np = noise_params('all', false, 'accel', true, 'thrust', cbThrust.Value, 'dir', cbDir.Value, ...
                          'target', cbTpos.Value || cbTvel.Value, 'grade', ddGrade.Value);
        np.thrust.sf  = efThrust.Value / 100;                    % [%] → [-]
        np.dir.mis    = efDir.Value * 1e-3;                      % [mrad] → [rad]
        np.target.sr  = cbTpos.Value * efTpos.Value;             % [m],   끄면 0
        np.target.sv  = cbTvel.Value * efTvel.Value / 100;       % [cm/s] → [m/s], 끄면 0
    end

    function runSim(~, ~)
        btnRun.Enable = 'off';
        restore = onCleanup(@() enableButton(btnRun));
        try
            ct = parseCoe(efTargetCoe.Value); cc = parseCoe(efChaserCoe.Value);
            t1 = efBurn1.Value; tof = efTOF.Value; tf = efTotalTime.Value;
            % 입력 검사 (main_rendezvous 와 같은 항목·문구)
            if tf < t1 + tof, error('전체 시뮬레이션 종료 시간이 2차 도착 시간(%g s)보다 짧습니다!', t1 + tof); end
            T_orbit = 2*pi*sqrt(ct(1)^3/mu);
            if tof >= T_orbit
                error(['목표 도달 소요 시간(TOF) %.6g s가 타겟 궤도주기 %.6g s 이상입니다.\n' ...
                       'CW/Lambert 단일 리볼루션 계획은 TOF < 1주기에서만 유효합니다.'], tof, T_orbit);
            end
            n = round(efImpCount.Value);
            if n == 2, mcc = []; else, mcc = parseMCC(efMCC.Value); end
            if numel(mcc) ~= n - 2
                error('기동 %d회에는 중간 기동 시각 %d개가 필요합니다 (현재 %d개).', n, n-2, numel(mcc));
            end
            if numel(unique(mcc)) < numel(mcc)
                error('중간 기동 시각이 중복됩니다 (현재 %s). 서로 다른 시각을 넣으세요.', strjoin(compose('%g', mcc), ' '));
            end
            if any(mcc <= t1 | mcc >= t1 + 0.95*tof)
                error('중간 기동 시각은 %g < t < %g s 여야 합니다 (현재 %s).', t1, t1 + 0.95*tof, strjoin(compose('%g', mcc), ' '));
            end
            d2r = pi/180;
            [rt0, vt0] = coe_to_rv(ct(1), ct(2), ct(3)*d2r, ct(4)*d2r, ct(5)*d2r, ct(6)*d2r, mu);
            [rc0, vc0] = coe_to_rv(cc(1), cc(2), cc(3)*d2r, cc(4)*d2r, cc(5)*d2r, cc(6)*d2r, mu);
            scen = ddScenario.Value;  pert = ddPert.Value;  a_max = efAccel.Value;  cut = ddCut.Value;
            np = makeNoise();  np0 = noise_params('all', false);

            R0 = cell(1,2);  R1 = cell(1,2);
            for m = 1:2
                lblStatus.Text = sprintf('[위성] 상태: 계산 중... %s (잡음 없음 / 잡음 있음)', mName{m}); drawnow;
                R0{m} = evaluate_noisy_finite(rt0,vt0,rc0,vc0,t1,tof,tf,a_max,1,mu,mKey{m},pert,mcc, ...
                                              struct('np',np0,'scen',scen,'cutoff',cut));      % 같은 규칙, 완벽한 센서
                rng(efSeed.Value);                                                             % 두 방식 = 같은 위성
                R1{m} = evaluate_noisy_finite(rt0,vt0,rc0,vc0,t1,tof,tf,a_max,1,mu,mKey{m},pert,mcc, ...
                                              struct('np',np,'scen',scen,'cutoff',cut));
            end
            S = struct('R0',{R0},'R1',{R1},'scen',scen,'tf',tf,'a_max',a_max,'np',np);
            S.r0 = cellfun(@(R) R.run(scen), R0, 'UniformOutput', false);
            S.r1 = cellfun(@(R) R.run(scen), R1, 'UniformOutput', false);

            % 텍스트·표
            F = R1{1}.F;  g = 9.80665;
            txt = sprintf('[참값] 이 위성의 가속도계: 영점 %+.0f µg, 스케일팩터 %+.0f ppm', F.b0/g*1e6, F.k*1e6);
            if np.thrust.on, txt = [txt sprintf(', 추력 %+.2f %%', F.eps_T*100)]; end
            if np.dir.on,    txt = [txt sprintf(', 지향 %.2f mrad', norm(F.th_mis)*1e3)]; end
            lblFixed.Text = txt;
            T = {};
            for m = 1:2
                r = S.r1{m};
                for j = 1:numel(r.burn)
                    b = r.burn(j);
                    T(end+1,:) = {sprintf('%s %d', mName{m}, j), sprintf('%.4f', b.dv_cmd), sprintf('%.3f', S.R1{m}.dur_plan(j)), ...
                        sprintf('%.3f', b.dur), sprintf('%.3f', b.t_cut), sprintf('%.3f', b.t_cut_ideal), ...
                        sprintf('%+.1f', (b.t_cut-b.t_cut_ideal)*1e3), sprintf('%+.2f', b.dv_err_along*1e3), sprintf('%+.1f', b.b_err)}; %#ok<AGROW>
                end
            end
            tbl.Data = T;
            % ② 기동 계획·위치 (잡음 있음 런)
            T2 = {};  v3 = @(v) sprintf('[%.3f, %.3f, %.3f]', v);
            for m = 1:2
                r = S.r1{m};  Rm = S.R1{m};
                for j = 1:numel(r.burn)
                    b = r.burn(j);
                    T2(end+1,:) = {sprintf('%s %d', mName{m}, j), sprintf('%.1f', Rm.t_burn(j)), sprintf('%.3f', b.t_start), ...
                        sprintf('%.3f', b.t_cut), v3(Rm.dv_plan(:,j)*1000), v3(trajPos(m, b.t_start)), v3(trajPos(m, b.t_cut))}; %#ok<AGROW>
                end
            end
            tbl2.Data = T2;
            % ③ 현재 상태 중 고정된 줄
            for m = 1:2
                r = S.r1{m};  dvn = vecnorm(S.R1{m}.dv_plan)*1000;
                stC(m).dv.Text = sprintf('[위성] %s 총 명령 ΔV %.3f m/s (기동 %d회) · 총 연소 %.2f s', ...
                                         mName{m}, sum(dvn), numel(dvn), sum([r.burn.dur]));
                stC(m).dmag.Text = ['[위성] 기동별 |ΔV| [m/s]: ' strjoin(compose('%.3f', dvn), ' / ')];
                stC(m).drift.Text = sprintf('[위성] 마지막 연소 끝 = 자연표류 시작: t = %.3f s', r.burn(end).t_cut);
            end
            nb = numel(S.r1{1}.burn);
            ddBurn.Items = compose('연소 %d', 1:nb);  ddBurn.ItemsData = 1:nb;  ddBurn.Value = 1;  manualBurn = false;
            lblNote.Text = sprintf('실선 = 잡음 있음, 점선 = 잡음 없음 · 컷오프: %s', cut);

            % 그리기 준비
            resetAxes();
            setupTrajErr();
            setupMethodPanels(ddShow.Value);
            setupECI();

            % 재생
            if cbAnim.Value
                frames = makeFrames(tf);
                dtf = efPlay.Value / numel(frames);  clk = tic;
                for i = 1:numel(frames)
                    if ~isvalid(fig), return; end
                    step(frames(i));
                    drawnow limitrate;
                    lag = i*dtf - toc(clk);
                    if lag > 0, pause(lag); end
                end
            end
            step(Inf);
            drawnow;
            lblStatus.Text = '[위성] 상태: 완료';
            lblTime.Text = sprintf('비행 시간: %.6g / %.6g 초', tf, tf);
            printReport();
        catch ME
            if isvalid(fig)
                lblStatus.Text = '상태: 오류 - 입력값을 확인하세요';
                if ~isempty(testMode), rethrow(ME); end
                uialert(fig, ME.message, '시뮬레이션 오류');
            end
        end
    end

    function printReport()
        % 명령창 최종 리포트 (main_rendezvous 와 같은 형식 + 잡음 없음/있음 두 줄)
        fprintf('\n============================================================\n');
        fprintf(' [최종 절대 상태 리포트 - 비행 종료(%.6g초) 시점]  시나리오 %d, 컷오프 %s, 시드 %d\n', ...
                S.tf, S.scen, ddCut.Value, efSeed.Value);
        fprintf('============================================================\n');
        for mm = [2 1]                                     % CW 먼저 (main_rendezvous 순서)
            nb = numel(S.r1{mm}.burn);
            for nz = 1:2
                if nz == 1, r = S.r0{mm}; tag = '잡음 없음'; else, r = S.r1{mm}; tag = '잡음 있음'; end
                fprintf(' [%s 체이서 (유한연소 %d회, %s)]\n', mName{mm}, nb, tag);
                fprintf('  - 절대 위치 [km]   : %13.4f, %13.4f, %13.4f\n', r.rc(:,end));
                fprintf('  - 절대 속도 [km/s] : %13.6f, %13.6f, %13.6f\n', r.vc(:,end));
                fprintf('  - 목표점 오차 [km]   : %13.6f\n\n', r.goal_err_tf/1000);
            end
        end
        fprintf('============================================================\n\n');
    end

%% ===================== 실시간 그리기 =====================
    function frames = makeFrames(tf)
        % 코스트는 성기게, 연소 구간(두 방식 모두)은 0.1 s 간격으로 촘촘하게
        base = 0:max(5, tf/400):tf;
        fine = [];
        for m = 1:2
            for b = S.r1{m}.burn
                fine = [fine, (b.t_start - 1):0.1:(b.t_cut + 1)]; %#ok<AGROW>
            end
        end
        frames = unique([base, fine, tf]);
    end

    function step(tt)
        for k = 1:numel(feeds), feeds{k} = advance(feeds{k}, tt); end
        S.tNow = min(tt, S.tf);
        for mm = 1:2
            p = trajPos(mm, S.tNow);
            if isgraphics(hHead(mm)),  set(hHead(mm), 'XData', p(1), 'YData', p(3)); end
            if isgraphics(hHead3(mm)), set(hHead3(mm), 'XData', p(1), 'YData', p(2), 'ZData', p(3)); end
        end
        if strcmp(ddView.Value, 'follow'), applyView(); end
        m = S.show;
        r = S.r1{m};
        % 보는 기동 : 새 연소가 시작되면 그 연소로 자동 전환 (사용자가 드롭다운으로 고르면 자동 전환 멈춤)
        jb = find([r.burn.t_start] <= tt, 1, 'last');
        if ~manualBurn
            if isfinite(tt) && ~isempty(jb) && jb ~= burnShown
                setupBurn(jb);
            elseif ~isfinite(tt) && burnShown == 0
                setupBurn(1);
            end
        end
        if ~isempty(velFeed)
            velFeed = advance(velFeed, tt);  rawFeed = advance(rawFeed, tt);
            if ~cutDrawn && tt >= r.burn(burnShown).t_cut
                drawCutLine(axV1, r.burn(burnShown));  cutDrawn = true;
            end
        end
        updateECI();
        % 텍스트
        if isfinite(tt)
            lblTime.Text = sprintf('비행 시간: %.1f / %.6g 초', tt, S.tf);
            inb = find([r.burn.t_start] <= tt & tt <= [r.burn.t_cut], 1);
            if ~isempty(inb), lblStatus.Text = sprintf('[위성] 상태: %s 연소 %d 중 — 가속도계로 ΔV를 쌓는 중', mName{m}, inb);
            elseif isempty(jb), lblStatus.Text = '[위성] 상태: 엔진 꺼짐 — 가속도계로 영점 추정 중';
            else, lblStatus.Text = sprintf('[위성] 상태: 연소 %d 끝, 엔진 꺼짐', jb);
            end
        end
        for mm = 1:2
            e0 = interp1(S.r0{mm}.t, vecnorm(S.r0{mm}.rho - S.R1{mm}.offset)*1000, min(tt, S.tf));
            e1 = interp1(S.r1{mm}.t, vecnorm(S.r1{mm}.rho - S.R1{mm}.offset)*1000, min(tt, S.tf));
            txt = sprintf('[참값] %s 목표점 오차: 잡음 있음 %.1f m  /  잡음 없음 %.1f m', mName{mm}, e1, e0);
            if mm == 1, lblErrL.Text = txt; else, lblErrC.Text = txt; end
            % ③ 현재 상태 (잡음 있음 런의 실제 궤적)
            tq = min(tt, S.tf);
            st = interp1(S.r1{mm}.t, [S.r1{mm}.rho; S.r1{mm}.rc; S.r1{mm}.vc]', tq)';
            stC(mm).rel.Text = sprintf('[참값] 상대위치 (LVLH): [%.3f, %.3f, %.3f] km', st(1:3));
            stC(mm).pos.Text = sprintf('[참값] 절대위치 (ECI): [%.1f, %.1f, %.1f] km', st(4:6));
            stC(mm).vel.Text = sprintf('[참값] 절대속도 (ECI): [%.4f, %.4f, %.4f] km/s', st(7:9));
        end
        updateEvents(tt);
    end

    function drawCutLine(ax, b)
        yyaxis(ax, 'left');
        xline(ax, b.t_cut - b.t_start, '-', sprintf('컷오프 %.3f s', b.t_cut - b.t_start), 'Color', cL, ...
              'LineWidth', 1.3, 'LabelVerticalAlignment', 'middle', 'HandleVisibility', 'off');
    end

    function f = advance(f, tt)
        k = f.ptr + find(f.t(f.ptr+1:end) <= tt, 1, 'last');
        if isempty(k) || k <= f.ptr, return; end
        idx = f.ptr+1:k;
        for li = 1:numel(f.h)
            if isempty(f.Z)
                addpoints(f.h(li), f.X(idx, min(li, size(f.X,2))), f.Y(idx, li));
            else
                addpoints(f.h(li), f.X(idx), f.Y(idx), f.Z(idx));
            end
        end
        f.ptr = k;
    end

    function f = newFeed(h, t, X, Y)
        f = struct('h', h, 't', t(:), 'X', X, 'Y', Y, 'Z', [], 'ptr', 0);
    end

    function f = newFeed3(h, t, P)
        % 3D 선 하나 : P = [x y z] (N×3)
        f = struct('h', h, 't', t(:), 'X', P(:,1), 'Y', P(:,2), 'Z', P(:,3), 'ptr', 0);
    end

    function setupTrajErr()
        feeds = {};
        % 궤적 : 범위는 궤적에 딱 맞추고(축척 1:1), 범례는 색·선 종류만. 표식은 글자로 바로 옆에 적는다
        allrho = [];
        for m = 1:2, allrho = [allrho, S.r0{m}.rho, S.r1{m}.rho]; end %#ok<AGROW>
        S.goal  = S.R1{1}.offset(:);
        S.trajX = [min([allrho(1,:), 0, S.goal(1)]), max([allrho(1,:), 0, S.goal(1)])];
        S.trajZ = [min([allrho(3,:), 0, S.goal(3)]), max([allrho(3,:), 0, S.goal(3)])];
        dg = 0;
        for m = 1:2
            for rr = {S.r0{m}, S.r1{m}}, dg = max(dg, norm(rr{1}.rho(:,end) - S.R1{m}.offset)); end
        end
        S.goalHalf = min(5, max(0.3, 1.3*dg));          % 도착 근처 보기 반폭 [km] : 끝점이 다 들어오게
        axTraj.DataAspectRatio = [1 1 1];
        rho_s = S.r0{1}.rho(:,1);
        plot(axTraj, 0, 0, 'kp', 'MarkerFaceColor', 'y', 'MarkerSize', 13, 'HandleVisibility', 'off');
        plot(axTraj, S.goal(1), S.goal(3), 'kd', 'MarkerFaceColor', [0 0.8 0.8], 'MarkerSize', 8, 'HandleVisibility', 'off');
        plot(axTraj, rho_s(1), rho_s(3), 'o', 'Color', cP, 'LineWidth', 1.5, 'MarkerSize', 8, 'HandleVisibility', 'off');
        text(axTraj, 0, 0, '  타겟', 'FontSize', 9, 'VerticalAlignment', 'top', 'Clipping', 'on');
        text(axTraj, S.goal(1), S.goal(3), '  목표점', 'FontSize', 9, 'VerticalAlignment', 'bottom', 'Clipping', 'on');
        text(axTraj, rho_s(1), rho_s(3), '  시작', 'FontSize', 9, 'Color', cP, 'VerticalAlignment', 'bottom', 'Clipping', 'on');
        for m = 1:2
            h0 = animatedline(axTraj, 'Color', mCol{m}, 'LineStyle', ':', 'LineWidth', 1.2, 'HandleVisibility', 'off');
            h1 = animatedline(axTraj, 'Color', mCol{m}, 'LineWidth', 1.6, 'HandleVisibility', 'off');
            feeds{end+1} = newFeed(h0, S.r0{m}.t, S.r0{m}.rho(1,:)', S.r0{m}.rho(3,:)'); %#ok<AGROW>
            feeds{end+1} = newFeed(h1, S.r1{m}.t, S.r1{m}.rho(1,:)', S.r1{m}.rho(3,:)'); %#ok<AGROW>
        end
        evts = struct('h', {}, 't', {}, 'P', {}, 'is3', {});
        addEventMarkers(axTraj, false);
        legendTraj(axTraj, 8, 'west');          % 왼쪽 가운데 = 궤적이 지나지 않는 자리 (위쪽은 도착 지점)
        hHead = gobjects(1, 2);
        for m = 1:2
            hHead(m) = plot(axTraj, NaN, NaN, 'o', 'MarkerFaceColor', mCol{m}, 'MarkerEdgeColor', 'k', 'MarkerSize', 6, 'HandleVisibility', 'off');
        end
        setupTraj3();
        S.tNow = 0;  applyView();
        S.nBase = numel(feeds);                         % 궤적 feed 수 (방법을 바꿔도 그대로 두는 것)
    end

    function legendTraj(ax, fs, loc)
        % 궤적 범례 : 왼쪽 열 = 방법·잡음, 오른쪽 열 = 기동 표식 (열 우선으로 채워짐)
        nb = numel(S.R1{1}.t_burn);
        plot(ax, NaN, NaN, '-', 'Color', cL, 'LineWidth', 2, 'DisplayName', 'Lambert');
        plot(ax, NaN, NaN, '-', 'Color', cC, 'LineWidth', 2, 'DisplayName', 'CW');
        plot(ax, NaN, NaN, '-', 'Color', 'k', 'LineWidth', 1.6, 'DisplayName', '잡음 있음');
        plot(ax, NaN, NaN, ':', 'Color', 'k', 'LineWidth', 1.4, 'DisplayName', '잡음 없음');
        plot(ax, NaN, NaN, 'kp', 'MarkerFaceColor', 'g', 'MarkerSize', 9, 'DisplayName', '1차 기준점');
        if nb > 2, plot(ax, NaN, NaN, 'kp', 'MarkerFaceColor', 'c', 'MarkerSize', 9, 'DisplayName', 'MCC 기준점'); end
        plot(ax, NaN, NaN, 'kp', 'MarkerFaceColor', [0.6 0.6 0.6], 'MarkerSize', 9, 'DisplayName', '도착 기준점 (방법 색)');
        plot(ax, NaN, NaN, 'x', 'Color', [0.3 0.3 0.3], 'MarkerSize', 8, 'LineWidth', 1.8, 'DisplayName', '점화·컷오프 (S/E)');
        legend(ax, 'Location', loc, 'NumColumns', 2, 'FontSize', fs);
    end

    function addEventMarkers(ax, is3)
        % 기동 표식 (잡음 있음 궤적 위, main_rendezvous 와 같은 모양)
        %   ★ 기준 시각 : 1차 = 녹색, 중간 기동(MCC) = 청록, 도착 = 방법 색      × 실제 점화·컷오프 시각 (방법 색)
        for m = 1:2
            tb = S.R1{m}.t_burn;  nb = numel(tb);  b = S.r1{m}.burn;
            sets = {tb(1), 'p', 'g', 11;  tb(2:nb-1), 'p', 'c', 11;  tb(nb), 'p', mCol{m}, 11;  [b.t_start, b.t_cut], 'x', 'none', 9};
            for q = 1:size(sets, 1)
                tv = sort(sets{q,1});  if isempty(tv), continue; end
                P = trajPos(m, tv(:))';  if size(P,1) ~= 3, P = P'; end
                if strcmp(sets{q,2}, 'x')
                    spec = {'x', 'Color', mCol{m}, 'MarkerSize', sets{q,4}, 'LineWidth', 2};
                else
                    spec = {'p', 'MarkerEdgeColor', 'k', 'MarkerFaceColor', sets{q,3}, 'MarkerSize', sets{q,4}};
                end
                if is3, h = plot3(ax, NaN, NaN, NaN, spec{:}, 'LineStyle', 'none', 'HandleVisibility', 'off');
                else,   h = plot(ax, NaN, NaN, spec{:}, 'LineStyle', 'none', 'HandleVisibility', 'off'); end
                evts(end+1) = struct('h', h, 't', tv(:)', 'P', P, 'is3', is3); %#ok<AGROW>
            end
        end
    end

    function updateEvents(tt, ks)
        if nargin < 2, ks = 1:numel(evts); end
        for k = ks
            if ~isgraphics(evts(k).h), continue; end
            ix = evts(k).t <= tt + 1e-9;
            if evts(k).is3
                set(evts(k).h, 'XData', evts(k).P(1,ix), 'YData', evts(k).P(2,ix), 'ZData', evts(k).P(3,ix));
            else
                set(evts(k).h, 'XData', evts(k).P(1,ix), 'YData', evts(k).P(3,ix));
            end
        end
    end

    function setupTraj3()
        % LVLH 3D : x 진행, y 궤도면 수직, z 반경 (축척 1:1:1). 궤도면 밖 성분은 추력 방향 잡음 등에서 생긴다
        ax = axTraj3;
        cla(ax, 'reset'); hold(ax, 'on'); grid(ax, 'on');
        rho_s = S.r0{1}.rho(:,1);
        plot3(ax, 0, 0, 0, 'kp', 'MarkerFaceColor', 'y', 'MarkerSize', 13, 'HandleVisibility', 'off');
        plot3(ax, S.goal(1), S.goal(2), S.goal(3), 'kd', 'MarkerFaceColor', [0 0.8 0.8], 'MarkerSize', 8, 'HandleVisibility', 'off');
        plot3(ax, rho_s(1), rho_s(2), rho_s(3), 'o', 'Color', cP, 'LineWidth', 1.5, 'MarkerSize', 8, 'HandleVisibility', 'off');
        text(ax, 0, 0, 0, '  타겟', 'FontSize', 9);
        text(ax, S.goal(1), S.goal(2), S.goal(3), '  목표점', 'FontSize', 9);
        text(ax, rho_s(1), rho_s(2), rho_s(3), '  시작', 'FontSize', 9, 'Color', cP);
        ally = [];
        for m = 1:2
            h0 = animatedline(ax, 'Color', mCol{m}, 'LineStyle', ':', 'LineWidth', 1.2, 'HandleVisibility', 'off');
            h1 = animatedline(ax, 'Color', mCol{m}, 'LineWidth', 1.6, 'HandleVisibility', 'off');
            feeds{end+1} = newFeed3(h0, S.r0{m}.t, S.r0{m}.rho'); %#ok<AGROW>
            feeds{end+1} = newFeed3(h1, S.r1{m}.t, S.r1{m}.rho'); %#ok<AGROW>
            ally = [ally, S.r0{m}.rho(2,:), S.r1{m}.rho(2,:)]; %#ok<AGROW>
        end
        addEventMarkers(ax, true);
        legendTraj(ax, 8, 'northwest');
        for m = 1:2
            hHead3(m) = plot3(ax, NaN, NaN, NaN, 'o', 'MarkerFaceColor', mCol{m}, 'MarkerEdgeColor', 'k', 'MarkerSize', 6, 'HandleVisibility', 'off');
        end
        ax.XLim = S.trajX + [-0.05 0.05]*diff(S.trajX);  ax.ZLim = S.trajZ + [-0.05 0.05]*diff(S.trajZ);
        yh = max(1.2*max(abs(ally)), 0.15*max(diff(S.trajX), diff(S.trajZ)));
        ax.YLim = [-yh yh];
        ax.DataAspectRatio = [1 1 1];
        view(ax, [-35 22]);
        xlabel(ax, '전진 (X) [km]'); ylabel(ax, '궤도면 수직 (Y) [km]'); zlabel(ax, '반경 (Z) [km]');
        title(ax, sprintf('LVLH 3D 궤적 [참값] — |y| 최대 %.1f m', max(abs(ally))*1000));
    end

    function setupMethodPanels(m)
        % 표시 방법 m 의 coast 가속도계 (실시간 feed 추가). 기동별 그래프는 setupBurn 이 그린다.
        S.show = m;  r = S.r1{m};  nb = numel(r.burn);
        velFeed = [];  rawFeed = [];  burnShown = 0;  cutDrawn = false;
        ug = 1e6/9.80665;  c = r.coast;
        cla(axCoast, 'reset'); hold(axCoast, 'on'); grid(axCoast, 'on');
        xlabel(axCoast, '시간 [s]'); ylabel(axCoast, '가속도계 출력 [µg]');
        title(axCoast, sprintf('%s : 엔진이 꺼진 동안 (평균 = 영점)', mName{m}));
        if ~isempty(c)
            hc = [animatedline(axCoast, 'LineStyle', 'none', 'Marker', '.', 'MarkerSize', 3, 'Color', [0.65 0.65 0.65], 'DisplayName', '측정값 (1 s) [위성]'), ...
                  animatedline(axCoast, 'Color', 'k', 'LineWidth', 1.3, 'DisplayName', '실제 영점 [참값]'), ...
                  animatedline(axCoast, 'Color', cL, 'LineWidth', 1.3, 'DisplayName', '추정 영점 [위성]')];
            feeds{end+1} = newFeed(hc, c(:,1), c(:,1), [c(:,2), c(:,4), c(:,3)]*ug);
            v = sort(c(:,2)*ug);  lo = v(max(1,round(0.005*numel(v))));  hi = v(max(1,round(0.995*numel(v))));
            if hi > lo, axCoast.YLim = [lo hi] + [-0.25 0.25]*(hi-lo); else, axCoast.YLim = lo + [-1 1]; end
            axCoast.XLim = [0 S.tf];
            for j = 1:nb, xline(axCoast, r.burn(j).t_start, 'b--', sprintf('%d', j), 'HandleVisibility', 'off'); end
            legend(axCoast, 'Location', 'southeast', 'FontSize', 9);
        end
        cla(axV1, 'reset'); grid(axV1, 'on'); title(axV1, '선택한 기동 : 속도 비교 (연소가 시작되면 표시)');
        cla(axRaw, 'reset'); grid(axRaw, 'on'); title(axRaw, '연소 중 가속도계 (연소가 시작되면 표시)');
    end

    function setupBurn(j)
        % 보는 기동 j : 속도 비교(왼쪽 아래) + 100 Hz 원자료(오른쪽 아래)를 같은 기동으로
        velFeed = setupVel(j);  rawFeed = setupRaw(j);
        burnShown = j;  cutDrawn = false;  ddBurn.Value = j;
    end

    function showBurnStatic(j)
        setupBurn(j);
        velFeed = advance(velFeed, Inf);  rawFeed = advance(rawFeed, Inf);
        drawCutLine(axV1, S.r1{S.show}.burn(j));  cutDrawn = true;
    end

    function onPickBurn()
        if ~isfield(S, 'r1'), return; end
        manualBurn = true;               % 이번 실행 동안은 자동 전환하지 않음
        showBurnStatic(ddBurn.Value);
    end

    function f = setupVel(j)
        m = S.show;  r = S.r1{m};  nb = numel(r.burn);  b = r.burn(j);  L = b.log;  ax = axV1;
        cla(ax, 'reset'); hold(ax, 'on'); grid(ax, 'on');
        tt = L(:,1) - b.t_start;
        yyaxis(ax, 'left');
        hv = [animatedline(ax, 'Color', 'k', 'LineWidth', 2.2, 'DisplayName', '실제 속도 증분 [참값]'), ...
              animatedline(ax, 'Color', cL, 'LineWidth', 1.4, 'LineStyle', '--', 'DisplayName', '가속도계로 잰 속도 증분 [위성]')];
        yline(ax, b.dv_cmd, '-', sprintf('목표 |ΔV| %.3f m/s', b.dv_cmd), 'Color', cG, 'LineWidth', 1, ...
              'LabelHorizontalAlignment', 'left', 'HandleVisibility', 'off');
        ax.YLim = [0 max(b.dv_cmd*1.12, 1e-3)];  ylabel(ax, '속도 증분 (연소 시작부터) [m/s]');  ax.YColor = 'k';
        yyaxis(ax, 'right');
        d = (L(:,6) - L(:,7))*1000;
        hd = animatedline(ax, 'Color', cP, 'LineWidth', 1.2, 'DisplayName', '차이 = 가속도계 - 실제 (오른쪽 축) [참값]');
        dm = max(1, max(abs(d))*1.3);  ax.YLim = [-dm dm];
        ylabel(ax, '차이 [mm/s]');  ax.YColor = cP;
        ax.XLim = [0, max([b.dur, S.R1{m}.dur_plan(j), 0.05])*1.06];
        xlabel(ax, '연소 시작부터 [s]');
        if j == nb, nm = sprintf('연소 %d (도착 제동)', j); else, nm = sprintf('연소 %d', j); end
        title(ax, sprintf('%s %s : 가속도계 속도 vs 실제 속도', mName{m}, nm));
        legend(ax, [hv hd], 'Location', 'southeast', 'FontSize', 9);
        f = newFeed([hv hd], L(:,1), tt, [L(:,7), L(:,6), d]);
    end

    function setupECI()
        % ECI 궤도 (지구 중심, 3D) : 지구 + 타겟 궤도 + 두 방식의 체이서 궤도, 지금 위치 표식
        % 같은 그림을 두 칸에 : 위 = 전체 (지구가 다 들어가게), 아래 탭 = 타겟 둘레 ±40 km (updateECI 가 매 순간 맞춘다)
        axs = [axECI, axECI2];
        rt = S.R1{1}.target_r;
        hN = cross(rt(:,1), S.R1{1}.target_v(:,1));      % 타겟 궤도면 수직 방향에서 내려다본다
        Re = 6378.137;
        [X, Y, Z] = sphere(36);
        for a = 1:2
            ax = axs(a);
            cla(ax, 'reset'); hold(ax, 'on'); grid(ax, 'on');
            surf(ax, Re*X, Re*Y, Re*Z, 'FaceColor', [0.55 0.75 1], 'EdgeColor', [0.4 0.55 0.8], 'EdgeAlpha', 0.25, ...
                 'FaceAlpha', 0.9, 'HandleVisibility', 'off');
            plot3(ax, rt(1,:), rt(2,:), rt(3,:), '-', 'Color', [0.35 0.35 0.35], 'LineWidth', 2, 'DisplayName', '타겟 궤도');
            for mm = 1:2
                rc = S.r1{mm}.rc;
                plot3(ax, rc(1,:), rc(2,:), rc(3,:), '-', 'Color', mCol{mm}, 'LineWidth', 1.4, 'DisplayName', [mName{mm} ' 체이서']);
            end
            hEci(a,1) = plot3(ax, NaN, NaN, NaN, 'kp', 'MarkerFaceColor', 'y', 'MarkerSize', 12, 'HandleVisibility', 'off');
            for mm = 1:2
                hEci(a,mm+1) = plot3(ax, NaN, NaN, NaN, 'o', 'MarkerFaceColor', mCol{mm}, 'MarkerEdgeColor', 'k', ...
                                     'MarkerSize', 6, 'HandleVisibility', 'off');
            end
            ax.DataAspectRatio = [1 1 1];  ax.PlotBoxAspectRatio = [1 1 1];
            view(ax, hN'/norm(hN));
            xlabel(ax, 'X_{ECI} [km]'); ylabel(ax, 'Y_{ECI} [km]'); zlabel(ax, 'Z_{ECI} [km]');
            legend(ax, 'Location', 'northwest', 'FontSize', 8);
        end
        L = 1.08*max(vecnorm(rt));
        axECI.XLim = [-L L];  axECI.YLim = [-L L];  axECI.ZLim = [-L L];
        title(axECI, {'ECI 궤도 (지구 중심, 궤도면 위에서 본 모습) [참값]', '두 위성은 20 km 차이라 겹쳐 보임 → 아래 ① 궤도 탭에 확대'}, 'FontSize', 10);
        title(axECI2, {'ECI 궤도 — 타겟 둘레 ±40 km 확대 [참값]', '타겟(★)을 따라감 · 궤도면 위에서 본 모습'}, 'FontSize', 10);
        updateECI();
    end

    function updateECI()
        if ~isgraphics(hEci(1,1)), return; end
        tt = S.tNow;
        pt = interp1(S.R1{1}.t, S.R1{1}.target_r', tt, 'linear', 'extrap');
        pc = cell(1, 2);
        for mm = 1:2, pc{mm} = interp1(S.r1{mm}.t, S.r1{mm}.rc', tt, 'linear', 'extrap'); end
        for a = 1:2
            set(hEci(a,1), 'XData', pt(1), 'YData', pt(2), 'ZData', pt(3));
            for mm = 1:2, set(hEci(a,mm+1), 'XData', pc{mm}(1), 'YData', pc{mm}(2), 'ZData', pc{mm}(3)); end
        end
        W = 40;  axECI2.XLim = pt(1) + [-W W];  axECI2.YLim = pt(2) + [-W W];  axECI2.ZLim = pt(3) + [-W W];   % 타겟을 가운데 두고 ±40 km
    end

    function f = setupRaw(j)
        r = S.r1{S.show};  b = r.burn(j);  L = b.log;
        tt = L(:,1) - b.t_start;
        cla(axRaw, 'reset'); hold(axRaw, 'on'); grid(axRaw, 'on');
        h = [animatedline(axRaw, 'LineStyle', 'none', 'Marker', '.', 'MarkerSize', 4, 'Color', [0.6 0.75 1], 'DisplayName', '측정값 (100 Hz) [위성]'), ...
             animatedline(axRaw, 'Color', 'k', 'LineWidth', 1.5, 'DisplayName', '실제 추력 가속도 (0.5 s 평균) [참값]'), ...
             animatedline(axRaw, 'Color', cL, 'LineWidth', 1.5, 'LineStyle', '--', 'DisplayName', '측정 - 추정 영점 (0.5 s 평균) [위성]')];
        yline(axRaw, S.a_max*1000, '-', 'Color', cG, 'HandleVisibility', 'off');
        % 마지막(컷오프) 걸음은 일부만 밀어 값이 작다 → 세로 범위와 0.5 s 평균선에서는 빼고, 평균선은 직전 값으로 끝낸다
        n = size(L,1);  ix = 1:max(1, n-1);
        Lf = L(ix,3);  m3 = median(Lf);  w3 = max(4*std(Lf), 2e-3);
        axRaw.YLim = m3 + [-1.6 1]*w3;
        ma2 = movmean(L(ix,2), 50);  ma4 = movmean(L(ix,4), 50);
        if n > 1, ma2(end+1) = ma2(end);  ma4(end+1) = ma4(end); end
        axRaw.XLim = [0, max([b.dur, S.R1{S.show}.dur_plan(j), 0.05])*1.05];
        xlabel(axRaw, '연소 시작부터 [s]'); ylabel(axRaw, '가속도 [m/s²]');
        title(axRaw, sprintf('%s 연소 %d : 가속도계 측정 (100 Hz)', mName{S.show}, j));
        legend(axRaw, 'Location', 'south', 'FontSize', 9);
        f = newFeed(h, L(:,1), tt, [L(:,3), ma2, ma4]);
    end

    function redrawStatic()
        % 표시 방법을 바꾸면 그 방법의 가속도계·기동 그래프를 결과로 바로 다시 그린다 (궤적·ECI 는 두 방법 다 보여 그대로)
        if ~isfield(S, 'r1'), return; end
        feeds = feeds(1:min(S.nBase, numel(feeds)));     % 궤적 feed 는 그대로
        setupMethodPanels(ddShow.Value);
        for k = S.nBase+1:numel(feeds), feeds{k} = advance(feeds{k}, Inf); end
        showBurnStatic(ddBurn.Value);
    end

    function p = trajPos(m, tt)
        p = interp1(S.r1{m}.t, S.r1{m}.rho', tt, 'linear', 'extrap');
    end

    function applyView()
        % 궤적 보기 (위 LVLH 2D 칸) : 전체 / 도착 근처 / 체이서 따라가기.  3D 는 아래 ① 궤도 탭에 늘 있다
        if ~isfield(S, 'trajX'), return; end
        switch ddView.Value
            case 'all'
                cx = mean(S.trajX);  cz = mean(S.trajZ);
                hx = diff(S.trajX)/2 + 0.05*diff(S.trajX);  hz = diff(S.trajZ)/2 + 0.05*diff(S.trajZ);
            case 'goal'
                cx = S.goal(1);  cz = S.goal(3);  hx = S.goalHalf;  hz = hx;
            otherwise   % follow
                p = trajPos(ddShow.Value, S.tNow);  cx = p(1);  cz = p(3);  hx = 3;  hz = 3;
        end
        fitLimits(axTraj, cx, cz, max(hx, 1e-3), max(hz, 1e-3));
    end

    function fitLimits(ax, cx, cz, hx, hz)
        % 축척 1:1 을 지키면서 그래프 칸을 꽉 채우도록, 칸의 가로세로비에 맞춰 짧은 쪽 범위를 늘린다
        ip = ax.InnerPosition;  r = ip(3)/ip(4);
        if hx/hz < r, hx = hz*r; else, hz = hx/r; end
        ax.XLim = cx + [-hx hx];  ax.YLim = cz + [-hz hz];
    end

    function popTraj()
        % 큰 창 : 왼쪽 전체 궤적, 오른쪽 도착 근처 (보고서 그림용)
        if ~isfield(S, 'r1'), return; end
        f = figure('Color', 'w', 'Name', 'LVLH 궤적 (크게 보기)', 'Position', [40 80 1450 700]);
        set(f, 'DefaultAxesFontName', 'Malgun Gothic', 'DefaultTextFontName', 'Malgun Gothic');
        tl = tiledlayout(f, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
        for q = 1:2
            ax = nexttile(tl);
            hold(ax, 'on'); grid(ax, 'on');
            rho_s = S.r0{1}.rho(:,1);
            % 표식은 범례 대신 바로 옆에 글자로, 범례는 색·선 종류 4개만 (화면 LVLH 칸과 같은 방식)
            plot(ax, 0, 0, 'kp', 'MarkerFaceColor', 'y', 'MarkerSize', 14, 'HandleVisibility', 'off');
            plot(ax, S.goal(1), S.goal(3), 'kd', 'MarkerFaceColor', [0 0.8 0.8], 'MarkerSize', 9, 'HandleVisibility', 'off');
            plot(ax, rho_s(1), rho_s(3), 'o', 'Color', cP, 'LineWidth', 1.5, 'MarkerSize', 9, 'HandleVisibility', 'off');
            text(ax, 0, 0, '  타겟', 'FontSize', 9, 'VerticalAlignment', 'top', 'Clipping', 'on');
            text(ax, S.goal(1), S.goal(3), '  목표점', 'FontSize', 9, 'VerticalAlignment', 'bottom', 'Clipping', 'on');
            text(ax, rho_s(1), rho_s(3), '  시작', 'FontSize', 9, 'Color', cP, 'VerticalAlignment', 'bottom', 'Clipping', 'on');
            for m = 1:2
                plot(ax, S.r0{m}.rho(1,:), S.r0{m}.rho(3,:), ':', 'Color', mCol{m}, 'LineWidth', 1.8, 'HandleVisibility', 'off');
                plot(ax, S.r1{m}.rho(1,:), S.r1{m}.rho(3,:), '-', 'Color', mCol{m}, 'LineWidth', 1.8, 'HandleVisibility', 'off');
                plot(ax, S.r0{m}.rho(1,end), S.r0{m}.rho(3,end), 's', 'Color', mCol{m}, 'MarkerSize', 7, 'HandleVisibility', 'off');
                plot(ax, S.r1{m}.rho(1,end), S.r1{m}.rho(3,end), 'o', 'MarkerFaceColor', mCol{m}, 'MarkerEdgeColor', 'k', ...
                     'MarkerSize', 7, 'HandleVisibility', 'off');
            end
            axis(ax, 'equal');
            % 기동 표식 (화면과 같은 모양, 전부 표시) — 큰 창 것은 evts 에 남기지 않는다
            nE = numel(evts);  addEventMarkers(ax, false);  updateEvents(Inf, nE+1:numel(evts));  evts = evts(1:nE);
            % 범례 : 방법·잡음 4개 + 기동 표식 (두 칸 공통), 도착 근처 칸에는 끝점 표식 2개를 더한다
            if q == 1, legendTraj(ax, 9, 'west'); else, legendTraj(ax, 9, 'northwest'); end
            if q == 2
                plot(ax, NaN, NaN, 'o', 'MarkerFaceColor', [0.5 0.5 0.5], 'MarkerEdgeColor', 'k', 'MarkerSize', 7, 'DisplayName', '끝점 (잡음 있음)');
                plot(ax, NaN, NaN, 's', 'Color', [0.3 0.3 0.3], 'MarkerSize', 7, 'DisplayName', '끝점 (잡음 없음)');
            end
            if q == 1
                xlim(ax, S.trajX + [-0.05 0.05]*diff(S.trajX));  ylim(ax, S.trajZ + [-0.05 0.05]*diff(S.trajZ));
                title(ax, 'LVLH 궤적 : 전체 [참값]');
            else
                xlim(ax, S.goal(1) + [-1 1]*S.goalHalf);  ylim(ax, S.goal(3) + [-1 1]*S.goalHalf);
                title(ax, sprintf('도착 근처 (목표점 ±%.0f m, 끝점 = t %.0f s) [참값]', S.goalHalf*1000, S.tf));
            end
            legend(ax, 'NumColumns', 2, 'FontSize', 9);
            xlabel(ax, '전진 (X) [km]');  ylabel(ax, '반경 (Z) [km]');
        end
        title(tl, sprintf('%s · 시드 %d', lblNote.Text, efSeed.Value), 'FontSize', 10);
    end

    function resetAxes()
        cla(axTraj); hold(axTraj, 'on'); grid(axTraj, 'on');
        xlabel(axTraj, '전진 (X) [km]'); ylabel(axTraj, '반경 (Z) [km]'); title(axTraj, 'LVLH 궤적 : CW vs Lambert [참값]');
        cla(axTraj3, 'reset'); grid(axTraj3, 'on'); title(axTraj3, 'LVLH 3D 궤적 [참값]');
        hHead3 = gobjects(1, 2);  evts = struct('h', {}, 't', {}, 'P', {}, 'is3', {});
        cla(axCoast, 'reset'); grid(axCoast, 'on'); title(axCoast, '엔진이 꺼진 동안 가속도계');
        cla(axV1, 'reset'); grid(axV1, 'on'); title(axV1, '선택한 기동 : 가속도계 속도 vs 실제 속도');
        cla(axECI, 'reset'); grid(axECI, 'on'); title(axECI, 'ECI 궤도 (지구 중심) [참값]');
        cla(axECI2, 'reset'); grid(axECI2, 'on'); title(axECI2, 'ECI 궤도 — 타겟 둘레 ±40 km 확대 [참값]');
        cla(axRaw, 'reset'); grid(axRaw, 'on'); title(axRaw, '연소 중 가속도계');
        hEci = gobjects(2, 3);
    end
end

%% ===================== 보조 함수 =====================
function lay = captureLayout(fig, pnlLeft, pnlTop)
% 창 맞춤용 : 화면 부품들의 처음 위치 [x y w h] 와, 어느 영역(왼쪽 제어판 / 위 결과 칸 / 그래프)에 속하는지 기억한다
types = {'uipanel', 'uilabel', 'uieditfield', 'uinumericeditfield', 'uidropdown', 'uibutton', 'uicheckbox', ...
         'uitable', 'uitabgroup', 'axes'};
h = findall(fig);
keep = false(size(h));
for k = 1:numel(h)
    if h(k) == fig || ~any(strcmp(h(k).Type, types)), continue; end
    if strcmp(h(k).Type, 'axes') && ~isempty(ancestor(h(k).Parent, 'axes')), continue; end
    keep(k) = true;
end
h = h(keep);
lay = struct('h', num2cell(h), 'P', arrayfun(@(x) x.Position, h, 'UniformOutput', false), 'grp', 0, 'top', false);
for k = 1:numel(lay)
    a = lay(k).h;
    while a.Parent ~= fig, a = a.Parent; end                 % 창 바로 아래 조상
    lay(k).top = (a == lay(k).h);
    if a == pnlLeft, lay(k).grp = 1; elseif a == pnlTop, lay(k).grp = 2; else, lay(k).grp = 3; end
end
end

function applyLayout(fig, lay, base)
% 1 왼쪽 제어판 : sx, sy 같은 비율 | 2 위 결과 칸 : 가로만 sx, 높이 그대로 창 위쪽에 붙임 | 3 그래프 : 남은 높이 비율 sy3
W = fig.Position(3);  H = fig.Position(4);
sx = W/base(1);  sy = H/base(2);
ip = find([lay.grp] == 2 & [lay.top], 1);                   % 위 결과 칸
P2 = lay(ip).P;  yTop0 = P2(2);                             % 원래 아래 끝 (그래프 영역의 위 끝)
sy3 = max(0.3, (H - (base(2) - yTop0)) / yTop0);
for k = 1:numel(lay)
    if ~isvalid(lay(k).h), continue; end
    P = lay(k).P;
    switch lay(k).grp
        case 1, Q = P .* [sx sy sx sy];
        case 2
            if lay(k).top, Q = [P(1)*sx, H - (base(2) - P(2)), P(3)*sx, P(4)];
            else,          Q = [P(1)*sx, P(2), P(3)*sx, P(4)]; end
        otherwise, Q = P .* [sx sy3 sx sy3];
    end
    lay(k).h.Position = Q;
end
end

function stC = makeStateCols(tab, mCol)
% '③ 현재 상태' 탭의 글자 칸 : 방법마다 한 열 (6줄)
for q = 1:2
    x0 = 8 + (q-1)*410;
    mk = @(yy, w) uilabel(tab, 'Text', '-', 'Position', [x0 yy 400 19], 'FontSize', 11, 'FontColor', mCol{q}, 'FontWeight', w);
    stC(q) = struct('dv', mk(98, 'bold'), 'rel', mk(78, 'normal'), 'pos', mk(58, 'normal'), ...
                    'vel', mk(38, 'normal'), 'dmag', mk(18, 'normal'), 'drift', mk(0, 'normal')); %#ok<AGROW>
end
end

function enableButton(btn), if isvalid(btn), btn.Enable = 'on'; end, end
function s = onoff(b), if b, s = 'on'; else, s = 'off'; end, end

function f = parseMCC(value)
cleaned = regexprep(value, '[\[\],;]', ' ');
if isempty(strtrim(cleaned)), f = []; return; end
if ~isempty(regexp(cleaned, '[^0-9eE+\-.\s]', 'once'))
    error('중간 기동 시각에는 숫자만 넣으세요. 예) 1850 또는 [1850 3160]');
end
f = sscanf(cleaned, '%f').';
if any(~isfinite(f)), error('중간 기동 시각을 숫자로 읽을 수 없습니다.'); end
end

function coe = parseCoe(value)
cleaned = regexprep(value, '[\[\],;]', ' ');
if ~isempty(regexp(cleaned, '[^0-9eE+\-.\s]', 'once'))
    error('궤도요소에는 숫자만 넣으세요 (6개).');
end
coe = sscanf(cleaned, '%f');
if numel(coe) ~= 6 || any(~isfinite(coe)) || coe(1) <= 0 || coe(2) < 0 || coe(2) >= 1
    error('궤도요소 6개를 숫자로 넣으세요 (a > 0, 0 <= e < 1).');
end
end
