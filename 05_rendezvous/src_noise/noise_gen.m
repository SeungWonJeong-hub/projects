function varargout = noise_gen(kind, np, h, bd)
% noise_gen
% 시뮬레이션의 잡음(난수)은 전부 이 파일에서 뽑는다. 다른 파일에는 randn 이 없다.
%
%   F        = noise_gen('fixed',  np)          런당 1회 뽑는 고정 오차 (바이어스, 스케일팩터, 추력 크기, 지향)
%   [n, bd]  = noise_gen('accel',  np, h, bd)   가속도계 매 샘플 : 백색잡음 n, 표류 바이어스 bd 갱신
%   nT       = noise_gen('thrust', np, h)       추력 크기 매 스텝 잡음 (비율)
%   th       = noise_gen('dir',    np, h)       추력 방향 매 스텝 지터 (횡방향 2축, rad)
%   [dr, dv] = noise_gen('target', np)          타겟 위치·속도 측정 오차 (km, km/s)
%
% np : noise_params 구조체 (세기와 on/off),  h : 그 샘플이 대표하는 시간 간격 [s]
%
% ─────────────────────────────────────────────────────────────────────────────
% 원칙 1. 정규분포 난수 하나 = randn.  N(0, σ²) 는  σ·randn.      (rand 는 균등분포라 안 쓴다)
% 원칙 2. "매 스텝" 잡음은 세기를 밀도(√Hz 당)로 정하고, 샘플 표준편차는
%             σ_샘플 = 밀도 / √h   ( = √(Q/h),  Q = 밀도² )
%         로 걸음 h 에 맞춰 키운다. 그래야 h 를 바꿔도 적분한 결과의 분산 Q·t 가 같다 (10/27 발표).
%         난수는 RK4 밖에서 칸당 1개만 뽑는다 (RK4 안에서 단계마다 새로 뽑으면 보정이 달라진다).
% 원칙 3. "런당 1회" 오차(바이어스, 스케일팩터, 추력 크기 오차, 정렬)는 켜질 때 한 번 뽑고 그 런 내내 고정.
%         매 스텝 다시 뽑으면 바이어스가 아니라 잡음이 되어 버린다.
% 원칙 4. 꺼진 잡음(on = false)도 randn 은 똑같이 뽑고 0 을 돌려준다 (2026-11-20 변경).
%         그래서 잡음 하나를 켜고 꺼도 같은 시드면 나머지 잡음의 실현값이 그대로다 (단계별 비교가 공정해진다).
%         예전에는 꺼지면 randn 을 건너뛰어, 켜고 끌 때마다 뒤의 난수 순서가 밀렸다.
% ─────────────────────────────────────────────────────────────────────────────

switch lower(kind)

    %% ───────── 런당 1회 : 고정 오차 ─────────
    case 'fixed'
        P = np.accel.P;
        F = struct('b0', 0, 'k', 0, 'bd0', 0, 'eps_T', 0, 'th_mis', [0; 0]);
        z = randn(6, 1);                 % 순서 고정 : b0, k, bd0, eps_T, th_mis(2)  — 꺼진 것도 뽑는다
        if np.accel.on
            F.b0  = P.sb0  * z(1);       % turn-on 바이어스 (영점 오차)   N(0, sb0²)   [m/s^2]  (데이터시트 "바이어스 반복도")
            F.k   = P.k_sf * z(2);       % 스케일팩터 오차                N(0, k_sf²)  [-]
            F.bd0 = P.B    * z(3);       % 표류 바이어스 초기값           N(0, B²)     [m/s^2]  (정상상태 분포에서 시작)
        end
        if np.thrust.on
            F.eps_T = np.thrust.sf * z(4);         % 추력 크기 고정 오차   N(0, sf²)  [-]   (추력·질량 불확실성)
        end
        if np.dir.on
            F.th_mis = np.dir.mis * z(5:6);        % 지향 고정 오차 2축    N(0, mis²) [rad] (추력기 정렬 + 자세 결정)
        end
        varargout = {F};

    %% ───────── 가속도계 : 매 샘플 ─────────
    case 'accel'
        % 입력 bd : 직전 표류 바이어스.  출력 n : 백색잡음,  bd : 갱신된 표류 바이어스
        z = randn(2, 1);                 % 순서 고정 : 표류 변화, 백색잡음 — 꺼져 있어도 뽑는다
        if ~np.accel.on
            varargout = {0, bd};
            return;
        end
        P = np.accel.P;

        % (1) 표류 바이어스 bd — 1차 Gauss-Markov (상관시간 T_B, 정상상태 표준편차 B)
        %     bd(k+1) = φ·bd(k) + B·√(1-φ²)·ξ,  φ = exp(-h/T_B)
        %     h 가 작으면 φ ≈ 1 이라 천천히 움직이고, h ≫ T_B 면 φ ≈ 0 이라 매번 새로 뽑는 것과 같다.
        phi = exp(-h / P.T_B);
        bd  = phi * bd + P.B * sqrt(1 - phi^2) * z(1);

        % (2) 백색잡음 n — 밀도 VRW [m/s^2/√Hz] 를 샘플 주기 h 로 보정
        %     σ_n = VRW/√h  = √(Q/h),  Q = VRW²        ← 10/27 발표의 σd = √(Q/Δt)
        %     LN-200S : VRW 35 µg/√Hz → h = 0.01 s 에서 350 µg, h = 1 s 에서 35 µg
        n = P.VRW / sqrt(h) * z(2);

        varargout = {n, bd};

    %% ───────── 추력기 크기 : 매 스텝 ─────────
    case 'thrust'
        % 실제 가속도 = a_max·(1 + eps_T + nT).  nT 는 비율, 밀도 nd [1/√Hz]
        %     σ_nT = nd/√h      (0.5 %/√Hz → h = 0.01 s 에서 5 %)
        z = randn;                                % 꺼져 있어도 뽑는다 (원칙 4)
        if np.thrust.on
            nT = np.thrust.nd / sqrt(h) * z;
        else
            nT = 0;
        end
        varargout = {nT};

    %% ───────── 추력 방향 : 매 스텝 ─────────
    case 'dir'
        % 실제 추력축 = 명령축 + (th_mis + th)·횡방향 기저.  th 는 두 축 지터, 밀도 nd [rad/√Hz]
        %     σ_th = nd/√h      (0.5 mrad/√Hz → h = 0.01 s 에서 5 mrad)
        z = randn(2, 1);                          % 꺼져 있어도 뽑는다 (원칙 4)
        if np.dir.on
            th = np.dir.nd / sqrt(h) * z;
        else
            th = [0; 0];
        end
        varargout = {th};

    %% ───────── 타겟 위치·속도 측정 : 계획할 때마다 ─────────
    case 'target'
        % 측정값 = 참값 + dr, + dv.  축별 독립, 매 계획 시각마다 새로 뽑는다 (샘플 주기 개념 없음 → h 불필요)
        %     dr ~ N(0, sr²) [m] → km,   dv ~ N(0, sv²) [m/s] → km/s
        z = randn(6, 1);                          % 꺼져 있어도 뽑는다 (원칙 4)
        if np.target.on
            dr = np.target.sr / 1000 * z(1:3);
            dv = np.target.sv / 1000 * z(4:6);
        else
            dr = zeros(3, 1);  dv = zeros(3, 1);
        end
        varargout = {dr, dv};

    otherwise
        error('noise_gen:kind', '알 수 없는 잡음 종류: %s  (fixed | accel | thrust | dir | target)', kind);
end
end
