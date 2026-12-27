function R = evaluate_noisy_finite(rt0,vt0,rc0,vc0,t1,tof,tf,a_max,dt,mu,method,pert,t_mcc,nopt)
% evaluate_noisy_finite
% rendezvous_1004 의 유한 연소(evaluate_maneuver_module 의 run_finite)에 잡음과 가속도계를 넣은 판.
% 1004 원본 파일은 고치지 않았다. 이 파일은 run_finite·plan 을 옮겨 적고 아래 세 가지를 더했다.
%
%   (1) 잡음 4곳 : 가속도계, 추력기 크기, 추력 방향, 타겟 위치 측정   (세기·on/off = noise_params)
%   (2) 가속도계 : coast 중 1 s 샘플로 바이어스 추정, 연소 중 100 Hz 샘플 (accel_read, bias_est_step)
%   (3) 컷오프   : 언제 엔진을 끄느냐
%                  'dv'    — 가속도계 값(바이어스 뺀 값)을 적분한 ΔV 가 명령 |ΔV| 에 닿으면 끈다   ← 기본 (2026-11-17 단계 1)
%                  'accel' — 1004 의 내적 컷오프 dot(v_ideal - v, u) <= 0, v = 연소 시작 속도 + 중력 전파 + 가속도계 적분
%                  ('truth' = 실제 속도로 내적 — 위성이 쓸 수 없어 2026-11-23 삭제. 잡음을 끄면 'accel' 과 같은 답이다)
%                  'timer' — 계획 연소 시간 |ΔV|/a_max 가 지나면 끈다 (센서 안 씀)
%                  컷오프 걸음 : 0.01 s 걸음마다 '걸음 전에' 남은 ΔV 와 예측 분량(지금까지 잰 평균 가속도 × 0.01 s)을 비교해
%                  일부(fr)만 밀고 끈다. 그 걸음의 측정값은 끈 뒤에야 읽는다 (2026-11-20, 미리 보기 제거).
%
%   R = evaluate_noisy_finite(rt0,vt0,rc0,vc0,t1,tof,tf,a_max,dt,mu,method,pert,t_mcc,nopt)
%
% 입력은 evaluate_maneuver_module 과 같은 뜻 (method 'CW'|'LAM', pert 'none'|'J2'|'J2~J5', t_mcc 중간 기동 시각, [] = 2회)
% nopt 필드 (기본값)
%   np      noise_params()   잡음 설정
%   cutoff  'dv'             'dv' | 'accel' | 'timer'
%   scen    5                돌릴 연소 시나리오 번호 (1~9, 여러 개 가능). 5 = Centered / Centered
%   h_burn  0.01             연소 중 걸음 = 가속도계 샘플 주기 [s]
%
% 출력 R (시나리오 s 마다 R.run(s))
%   .t                     시각 [s]
%   .rho                   LVLH 상대위치 [km] (x 진행, y 궤도면 수직, z 반경 바깥)
%   .rc, .vc               체이서 ECI 위치 [km]·속도 [km/s]
%   .goal_err_tf [m]       종료 tf 의 목표점 오차 |ρ - offset|
%   .goal_err_arr [m]      마지막 연소가 끝난 직후 격자 시각의 목표점 오차
%   .burn(j)               기동 j : t_start, t_cut(실제 컷오프), t_plan_end(계획 종료 = 시작 + |ΔV|/a_max),
%                          t_cut_ideal(실제 속도를 알았다면 끊었을 시각), dur, dv_cmd [m/s], dv_err_along, dv_err_lat [m/s],
%                          b_err [µg] = 연소 시작 때 고정한 추정 영점 b̂ - 실제 영점(b0+bd)  (음수 → 보정값이 크게 나와 일찍 끈다),
%                          dv_err_along = (실제로 쌓인 ΔV - 명령 ΔV)·u [m/s] (음수 = 덜 밀었다), dv_err_lat = 그 옆 방향 크기 [m/s],
%                          log : 가속도계 100 Hz 기록 표, 한 줄 = 0.01 s 한 걸음, 10열
%                            1 걸음 끝 시각 [s]   2 실제 추력 가속도 [m/s²]   3 가속도계 측정값 [m/s²]
%                            4 측정 - 고정 영점 [m/s²]   5 고정 영점 b̂ [m/s²]
%                            6 가속도계로 쌓은 ΔV [m/s] (걸음 뒤)   7 실제로 쌓인 추력축 ΔV [m/s] (걸음 뒤)   8 명령 |ΔV| [m/s]
%                            9 남은 ΔV, 가속도계 기준 [m/s] (걸음 전)   10 남은 ΔV, 실제 기준 [m/s] (걸음 전)
%                            ('dv' 가 아닌 방식에서 9·10 열은 내적 dot(v_ideal - v, u)).  컷오프 줄은 걸음 일부만 민다
%   .coast                 coast 가속도계 기록 표 [t, a_meas, b_hat, b_true] (m/s^2)
% 공통 : R.t_burn, R.dv_plan [km/s], R.windows, R.labels, R.F(런당 고정 오차), R.offset, R.ri (계획 기준 궤적)

%% 0. 기본값
if nargin < 13, t_mcc = []; end
if nargin < 14, nopt = struct(); end
d = struct('np', [], 'cutoff', 'dv', 'scen', 5, 'h_burn', 0.01);
f = fieldnames(nopt);
for i = 1:numel(f), d.(f{i}) = nopt.(f{i}); end
if isempty(d.np), d.np = noise_params(); end
np = d.np;
cutoff = validatestring(d.cutoff, {'dv', 'accel', 'timer'});
method = validatestring(method, {'CW', 'LAM'});
rt0=rt0(:); vt0=vt0(:); rc0=rc0(:); vc0=vc0(:);
offset = [1;0;0];
t2 = t1 + tof;
t_mcc = sort(t_mcc(:)).';
if any(t_mcc<=t1 | t_mcc>=t1+0.95*tof)
    error('Noisy:MCC','중간 기동 시각은 %g < t < %g s 여야 합니다.', t1, t1+0.95*tof);
end

%% 1. N회 임펄스 계획 (1004 run_finite 1단계와 같다 — 차이: 타겟 위치·속도는 측정값)
t = unique([0:dt:tf, tf, t1, t_mcc, t2]);
N = numel(t);
t_burn = [t1, t_mcc, t2];
nb = numel(t_burn);
i_burn = arrayfun(@(x) find(t==x,1), t_burn);
[rt,vt] = propagate(t,rt0,vt0,mu,pert);

rc_imp = zeros(3,N); vc_imp = rc_imp; rc_imp(:,1)=rc0; vc_imp(:,1)=vc0;
dv = zeros(3,nb);
for k = 1:N
    j = find(i_burn == k, 1);
    if ~isempty(j)
        [dr, dvm] = noise_gen('target', np);          % 타겟 측정 잡음 (꺼져 있으면 0)
        rtm = rt(:,k) + dr;  vtm = vt(:,k) + dvm;
        if j < nb                                     % 투입·중간 기동 : CW/Lambert 계획
            dj = plan(rtm,vtm,rc_imp(:,k),vc_imp(:,k),t2-t(k),dt,mu,method,offset);
        else                                          % 도착 제동 : 목표점 속도에 맞춤
            C2 = make_lvlh_frame(rtm,vtm);
            om = cross(rtm,vtm)/norm(rtm)^2;
            dj = (vtm + cross(om,C2*offset)) - vc_imp(:,k);
        end
        vc_imp(:,k) = vc_imp(:,k) + dj;
        dv(:,j) = dj;
    end
    if k < N
        [rc_imp(:,k+1),vc_imp(:,k+1)] = rk4_orbit_step(rc_imp(:,k),vc_imp(:,k),t(k+1)-t(k),mu,[],pert);
    end
end

%% 2. 연소 시간과 9개 시나리오 창 (1004 와 같다)
dur = vecnorm(dv) / a_max;
shifts = @(dd) [-dd, 0; -dd/2, dd/2; 0, dd];
names = {'Pre','Centered','Post'};
windows = zeros(9, nb, 2);  labels = cell(9,1);
for a = 1:3
    for b = 1:3
        s = (a-1)*3 + b;
        labels{s} = [names{a},' / ',names{b}];
        for j = 1:nb
            w = shifts(dur(j));
            if j < nb, windows(s,j,:) = t_burn(j) + w(a,:);
            else,      windows(s,j,:) = t_burn(j) + w(b,:);
            end
        end
    end
end

%% 3. 연소 경계를 넣은 격자로 기준 궤적과 기동별 이상 궤적 (1004 와 같은 식)
% 계산량 줄이기 (2026-11-17, 결과는 같음):
%  (a) 타겟은 1단계 격자 값을 그대로 쓰고, 새로 끼운 연소 경계 시각만 바로 앞 격자점에서 짧게 전파한다.
%  (b) 기동별 이상 궤적은 1004 처럼 전 구간을 전파하지 않고 연소 창 시작 시각 값만 구한다.
%      연소 중에는 4절에서 0.01 s 칸마다 같이 전파한다.
%  (c) 임펄스 기준 궤적 ri 는 마지막 기동 시각까지만 전파한다 (그 뒤는 NaN).
t_old = t;  rt_old = rt;  vt_old = vt;
t = unique([t_old, reshape(windows,1,[])]);
N = numel(t);
i_burn = arrayfun(@(x) find(t==x,1), t_burn);
rt = zeros(3,N); vt = rt;
[isOld, loc] = ismember(t, t_old);
rt(:,isOld) = rt_old(:,loc(isOld));  vt(:,isOld) = vt_old(:,loc(isOld));
for k = find(~isOld)
    kp = find(t_old < t(k), 1, 'last');
    [rt(:,k), vt(:,k)] = rk4_orbit_step(rt_old(:,kp), vt_old(:,kp), t(k)-t_old(kp), mu, [], pert);
end
ri = nan(3,N); vi = ri; ri(:,1)=rc0; vi(:,1)=vc0;
for k = 1:i_burn(end)
    j = find(i_burn == k, 1);
    if ~isempty(j), vi(:,k) = vi(:,k) + dv(:,j); end
    if k < i_burn(end)
        [ri(:,k+1),vi(:,k+1)] = rk4_orbit_step(ri(:,k),vi(:,k),t(k+1)-t(k),mu,[],pert);
    end
end
% id0(s,j) : 시나리오 s 기동 j 의 연소 창 시작 격자 번호,  rid0/vid0 : 그 시각의 이상 상태
id0 = zeros(9,nb);  rid0 = zeros(3,9,nb);  vid0 = rid0;
for j = 1:nb
    idx = i_burn(j);
    for s = 1:9
        k0 = find(t == windows(s,j,1), 1);
        id0(s,j) = k0;
        r = ri(:,idx);  v = vi(:,idx);
        for k = idx-1:-1:k0                       % 창 시작이 기준 시각보다 앞이면 거꾸로 전파
            [r, v] = rk4_orbit_step(r, v, t(k)-t(k+1), mu, [], pert);
        end
        rid0(:,s,j) = r;  vid0(:,s,j) = v;        % (Post 는 k0 = idx 라 그대로)
    end
end
u_dv = dv ./ max(vecnorm(dv), eps);

%% 4. 잡음이 든 유한 연소
F = noise_gen('fixed', np);        % 런당 고정 오차 — 위성 한 대의 성질이라 시나리오끼리 같게 둔다
R = struct('t',t,'t_burn',t_burn,'dv_plan',dv,'dur_plan',dur,'windows',windows,'labels',{labels}, ...
           'F',F,'offset',offset,'ri',ri,'target_r',rt,'target_v',vt,'cutoff',cutoff,'method',method,'pert',pert);
R.run = struct([]);

for s = d.scen(:).'
    [S, E] = accel_init(np, F);
    rc = zeros(3,N); vc = rc; rho = rc;
    rc(:,1)=rc0; vc(:,1)=vc0;
    active = false(1,nb); done = false(1,nb);
    burn = repmat(struct('t_start',NaN,'t_cut',NaN,'t_plan_end',NaN,'t_cut_ideal',NaN,'dur',0, ...
                         'dv_cmd',NaN,'dv_err_along',NaN,'dv_err_lat',NaN,'b_err',NaN,'log',[], ...
                         'b_frozen',0,'v_hat',[],'r_hat',[],'v0',[],'dv_true',[],'dv_hat',0,'elapsed',0, ...
                         'e1',[],'e2',[],'r_id',[],'v_id',[],'dp_end',0), 1, nb);
    coast = nan(N,4);  nc = 0;
    k_after_last = N;

    for k = 1:N
        [rho(:,k),~] = eci_to_lvlh(rt(:,k),vt(:,k),rc(:,k),vc(:,k));
        if k == N, break; end
        h = t(k+1)-t(k);
        for j = 1:nb
            if ~done(j) && ~active(j) && t(k) >= windows(s,j,1) - 1e-9, active(j) = true; end
        end
        j = find(active, 1);

        if isempty(j)
            %% coast : 추력 0, 가속도계 1샘플로 바이어스 추정
            [rc(:,k+1),vc(:,k+1)] = rk4_orbit_step(rc(:,k),vc(:,k),h,mu,[],pert);
            [a_meas, S, b_true] = accel_read(S, 0, h);
            E = bias_est_step(E, a_meas, h);
            nc = nc + 1;  coast(nc,:) = [t(k+1), a_meas, E.b_hat, b_true];
            continue;
        end

        %% 연소 중인 격자 칸 : h_burn 간격으로 잘게 나눠 계산
        B = burn(j);
        if isnan(B.t_start)                       % 이 기동의 첫 칸 — 바이어스 동결, 추정 상태 초기화
            B.t_start    = t(k);
            B.t_plan_end = t(k) + dur(j);
            B.dv_cmd     = norm(dv(:,j))*1000;
            B.b_frozen   = E.b_hat;
            if S.ideal, B.b_err = 0; else, B.b_err = (E.b_hat - (S.b0 + S.bd))/9.80665*1e6; end
            B.v_hat = vc(:,k);  B.r_hat = rc(:,k);  % 연소 시작 상태는 항법으로 안다고 가정
            B.v0 = vc(:,k);  B.dv_true = zeros(3,1);  B.dv_hat = 0;  B.elapsed = 0;
            e1 = cross(u_dv(:,j),[0;0;1]); if norm(e1) < 1e-6, e1 = cross(u_dv(:,j),[0;1;0]); end
            if norm(e1) < 1e-12, B.e1 = [1;0;0]; B.e2 = [0;1;0];      % 명령 ΔV = 0 (축 없음) : 추력은 fr = 0 으로 0 이 된다
            else, B.e1 = e1/norm(e1);  B.e2 = cross(u_dv(:,j), B.e1); end
            B.log = zeros(0,10);
            if k ~= id0(s,j), error('Noisy:Window','연소 창 시작 격자 불일치 (기동 %d).', j); end
            B.r_id = rid0(:,s,j);  B.v_id = vid0(:,s,j);
        end
        u = u_dv(:,j);
        n_sub = max(1, ceil(h/d.h_burn - 1e-9));  hs = h/n_sub;
        r_c = rc(:,k);  v_c = vc(:,k);  tt = t(k);
        r_id = B.r_id;  v_id = B.v_id;     % 이상 궤적은 칸 안에서도 같이 전파한다
        cutNow = false;
        for m = 1:n_sub
            if active(j)
                % 실제 추력 : 크기·방향 잡음 (난수는 RK4 밖에서 칸당 1개, 밀도/√h)
                th  = F.th_mis + noise_gen('dir', np, hs);
                ua  = u + th(1)*B.e1 + th(2)*B.e2;  nua = norm(ua);  if nua > 0, ua = ua/nua; end
                mag = a_max * (1 + F.eps_T + noise_gen('thrust', np, hs));      % [km/s^2]
                % 이번 걸음을 다 밀지, 일부만 밀고 끌지는 걸음 '전에' 정한다 (위성은 아직 이 걸음의 측정값을 모른다).
                % 이번 걸음 분량 예측 = 지금까지 가속도계로 잰 평균 가속도 × hs (연소 첫 걸음은 공칭 a_max)
                if B.elapsed > 0, a_pred = B.dv_hat / B.elapsed; else, a_pred = a_max; end   % [km/s^2]
                if strcmp(cutoff, 'dv')                 % 남은 ΔV = 명령 |ΔV| - 지금까지 쌓인 ΔV
                    dp_hat  = norm(dv(:,j)) - B.dv_hat;             % 가속도계로 쌓은 값 기준
                    dp_true = norm(dv(:,j)) - dot(B.dv_true, u);    % 실제로 쌓인 값 기준
                else                                    % 1004 내적 기준
                    dp_hat  = dot(v_id - B.v_hat, u);       % 가속도계로 안 속도 기준
                    dp_true = dot(v_id - v_c, u);           % 실제 속도 기준
                end
                switch cutoff
                    case 'dv',    rem = dp_hat;                 inc = a_pred*hs;
                    case 'accel', rem = dp_hat;                 inc = a_pred*hs;
                    case 'timer', rem = dur(j) - B.elapsed;     inc = hs;
                end
                if rem <= 0,        fr = 0;
                elseif rem <= inc,  fr = rem/inc;
                else,               fr = 1;
                end
                acc = mag*ua*fr;                       % 이 걸음의 평균 추력 가속도 (컷오프 걸음은 fr 만큼만)
                % 가속도계 : 추력축에 정렬 → 크기만 잰다 (방향 오차는 못 본다). 이 걸음 동안의 평균 가속도를 잰다
                [a_meas, S] = accel_read(S, mag*fr*1000, hs);                    % [m/s^2]
                a_corr = (a_meas - B.b_frozen)/1000;                             % [km/s^2]
                [r_c, v_c]     = rk4_orbit_step(r_c, v_c, hs, mu, acc, pert);
                [B.r_hat, B.v_hat] = rk4_orbit_step(B.r_hat, B.v_hat, hs, mu, a_corr*u, pert);
                B.dv_true = B.dv_true + acc*hs;
                B.dv_hat  = B.dv_hat + a_corr*hs;
                B.elapsed = B.elapsed + fr*hs;
                B.log(end+1,:) = [tt+hs, mag*fr*1000, a_meas, a_corr*1000, B.b_frozen, ...
                                  B.dv_hat*1000, dot(B.dv_true,u)*1000, B.dv_cmd, dp_hat*1000, dp_true*1000];
                if fr < 1                               % 컷오프
                    active(j) = false;  done(j) = true;  cutNow = true;
                    B.t_cut = tt + fr*hs;  B.dur = B.elapsed;
                end
            else
                % 같은 칸 안에서 컷오프 뒤 남은 시간 : coast
                [r_c, v_c] = rk4_orbit_step(r_c, v_c, hs, mu, [], pert);
                [a_meas, S] = accel_read(S, 0, hs);
                E = bias_est_step(E, a_meas, hs);
            end
            [r_id, v_id] = rk4_orbit_step(r_id, v_id, hs, mu, [], pert);
            if cutNow                                   % 끈 걸음 끝의 '실제 남은 ΔV' (정답 컷오프 계산용)
                if strcmp(cutoff, 'dv'), B.dp_end = norm(dv(:,j)) - dot(B.dv_true, u);
                else,                    B.dp_end = dot(v_id - v_c, u); end
                cutNow = false;
            end
            tt = tt + hs;
        end
        rc(:,k+1) = r_c;  vc(:,k+1) = v_c;
        B.r_id = r_id;  B.v_id = v_id;
        if done(j)
            % 실제 값을 알았다면 언제 끊었을까 : 끈 걸음 끝의 남은 실제 ΔV / 실제 축 가속도
            %   'dv' : 정답 = 실제로 쌓인 ΔV 가 명령 |ΔV| 에 닿는 시각,  내적 방식 : 실제 속도로 본 내적이 0 이 되는 시각
            B.t_cut_ideal = B.t_cut + B.dp_end/(a_max*(1+F.eps_T));
            de = B.dv_true - dv(:,j);
            B.dv_err_along = dot(de,u)*1000;
            B.dv_err_lat   = norm(de - dot(de,u)*u)*1000;
            if j == nb, k_after_last = k+1; end
        end
        burn(j) = B;
    end

    burn = rmfield(burn, intersect(fieldnames(burn), {'b_frozen','v_hat','r_hat','v0','dv_true','dv_hat','elapsed','e1','e2','r_id','v_id','dp_end'}));
    R.run(s).t = t;
    R.run(s).rho = rho;  R.run(s).rc = rc;  R.run(s).vc = vc;
    R.run(s).goal_err_tf  = norm(rho(:,end) - offset)*1000;
    R.run(s).goal_err_arr = norm(rho(:,k_after_last) - offset)*1000;
    R.run(s).t_arr = t(k_after_last);
    R.run(s).burn = burn;
    R.run(s).coast = coast(1:nc,:);
    R.run(s).label = labels{s};
end
end


%% ========================= 1004 와 같은 계획 함수 =========================
function DV1 = plan(rt,vt,rc,vc,tof,dt,mu,method,offset)
tg = unique([0:dt:tof, tof]);
[rp,vp] = propagate(tg,rt,vt,mu,'none');          % 계획은 2체
rt2 = rp(:,end); vt2 = vp(:,end);
C2 = make_lvlh_frame(rt2,vt2);
goal_r = rt2 + C2*offset;
omega  = cross(rt2,vt2)/norm(rt2)^2;
goal_v = vt2 + cross(omega,C2*offset);
h1 = cross(rc,vc);
ta = mod(atan2d(dot(cross(rc,goal_r),h1/norm(h1)),dot(rc,goal_r)),360);
if strcmp(method,'CW')
    [rho,vrel,C1] = eci_to_lvlh(rt,vt,rc,vc);
    n = sqrt(mu/norm(rt)^3);
    [d1,~] = cw_stm_delta_v(rho-offset,vrel,n,tof);
    DV1 = C1*d1;
else
    tm = 1; if ta > 180, tm = -1; end
    [DV1,~,alarm] = LambertSolver(rc,vc,goal_r,goal_v,tof,mu,tm);
    if alarm ~= 0
        error('Noisy:Lambert','Lambert solver failed (code %d, angle %.2f deg).',alarm,ta);
    end
    DV1 = DV1(:);
end
end

function [r,v] = propagate(t,r0,v0,mu,pert)
r = zeros(3,numel(t)); v = r; r(:,1)=r0; v(:,1)=v0;
for k = 1:numel(t)-1
    [r(:,k+1),v(:,k+1)] = rk4_orbit_step(r(:,k),v(:,k),t(k+1)-t(k),mu,[],pert);
end
end
