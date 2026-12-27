function np = noise_params(varargin)
% noise_params
% 랑데부 시뮬레이션에 넣는 잡음 4곳의 세기와 on/off 를 한 구조체로 돌려준다.
%
%   np = noise_params                         % 네 곳 모두 ON, 가속도계 LN-200S
%   np = noise_params('all', false)           % 모두 OFF (잡음 없는 기준)
%   np = noise_params('all', false, 'accel', true)   % 가속도계만
%   np = noise_params('grade', 'QA3000')      % 가속도계 등급 바꾸기
%
% 이름-값 옵션 : 'all', 'accel', 'thrust', 'dir', 'target' (논리값), 'grade' ('QA3000'|'LN200S'|'STIM300')
%
% [잡음 네 곳과 모델]
%  1) 가속도계 np.accel  : a_meas = (1+k)·a + b0 + bd(t) + n,  n ~ N(0, (VRW/√h)²)  (h = 샘플 주기)
%                          → 잡음 세기 Q = VRW², 샘플 σ = √(Q/h)  (10/27 발표의 보정 그대로)
%                          값은 sensor_params (데이터시트). 바이어스는 coast 구간 EMA(시정수 tau)로 추정해 뺀다.
%  2) 추력기 크기 np.thrust : a_act = a_max·(1 + sf_err + n_T),  sf_err ~ N(0, sf²) 런당 1회(추력/질량 불확실성),
%                          n_T ~ N(0, (nd/√h)²) 매 스텝(추력 잡음, nd 는 밀도 [1/√Hz])
%  3) 추력 방향 np.dir    : 실제 추력축 = 명령축 + θ1·e1 + θ2·e2,  θ = mis·randn (런당 1회, 정렬/지향 오차)
%                          + nd/√h·randn (매 스텝, 지향 지터 밀도 [rad/√Hz])
%  4) 타겟 위치 np.target : 기동 계획에 쓰는 타겟 위치·속도 = 참값 + N(0, sr²), N(0, sv²) (축별, 계획 시각마다 새로)
%
% 매 스텝 뽑는 잡음은 모두 "밀도/√h" 로 넣는다 → RK4 밖에서 칸당 1개, 분산이 h 에 무관 (Q/Δt 보정).
%
% [수치 출처]  ★ = 가정치. 데이터시트 값은 sensor_params.m 참고.
%  추력 크기 오차 3 %      : accel_0915/demo3 와 같은 값 (추력·질량 불확실성, ★)
%  추력 잡음 밀도 0.5 %/√Hz : ★ (100 Hz 샘플에서 5 % rms)
%  지향 오차 2 mrad (0.11°) : 별추적기 자세 결정 0.1° 급 + 추력기 정렬 오차를 합친 수준 (★)
%  지향 지터 0.5 mrad/√Hz  : ★
%  타겟 위치 10 m, 속도 1 cm/s : 상대 GPS 급 상대항법 정밀도 수준 (Fehse 7장 참고, ★)

p = inputParser;
p.addParameter('all',    true,  @islogical);
p.addParameter('accel',  [],    @(x) isempty(x) || islogical(x));
p.addParameter('thrust', [],    @(x) isempty(x) || islogical(x));
p.addParameter('dir',    [],    @(x) isempty(x) || islogical(x));
p.addParameter('target', [],    @(x) isempty(x) || islogical(x));
p.addParameter('grade',  'LN200S', @ischar);
p.parse(varargin{:});
r = p.Results;
pick = @(v) ifelse(isempty(v), r.all, v);

%% 1) 가속도계
np.accel.on    = pick(r.accel);
np.accel.grade = r.grade;
np.accel.P     = sensor_params(r.grade);   % VRW, sb0, k_sf, B, T_B, tau, a_max, res
np.accel.gate_k     = 5;                   % 추력 검출 문턱 = gate_k·σ_n(h)
np.accel.gate_floor = 10 * np.accel.P.sb0; % 문턱 하한 (초기 b_hat = 0 일 때 바이어스를 추력으로 오인하지 않게)

%% 2) 추력기 크기
np.thrust.on = pick(r.thrust);
np.thrust.sf = 0.03;      % 런당 고정 크기 오차 1σ [-]        ★
np.thrust.nd = 0.005;     % 매 스텝 크기 잡음 밀도 [1/√Hz]     ★

%% 3) 추력 방향
np.dir.on  = pick(r.dir);
np.dir.mis = 2e-3;        % 런당 고정 지향 오차 1σ [rad] (0.11°), 횡방향 두 축 각각   ★
np.dir.nd  = 0.5e-3;      % 매 스텝 지향 지터 밀도 [rad/√Hz]                 ★

%% 4) 타겟 위치·속도 측정
np.target.on = pick(r.target);
np.target.sr = 10;        % 위치 1σ [m]   (축별)   ★
np.target.sv = 0.01;      % 속도 1σ [m/s] (축별)   ★

end

function out = ifelse(c, a, b)
if c, out = a; else, out = b; end
end
