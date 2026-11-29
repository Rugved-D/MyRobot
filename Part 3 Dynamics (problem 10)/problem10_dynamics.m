clear
syms theta1 theta2 theta3 theta4 real
syms dtheta1 dtheta2 dtheta3 dtheta4 real

q = [theta1; theta2; theta3; theta4];
dq = [dtheta1; dtheta2; dtheta3; dtheta4];

%% Step 1 - Masses, inertia estimate Io and local inertia tensors (SI units)
m1 = 0.06;
m2 = 0.08;
m3 = 0.08;
m4 = 0.04;

L1 = 0.050;
Io = (1/12) * m1 * L1^2; % 1.25e-5 kg*m^2 (slender rod approx. for link 1)

D1_bar = [Io, 0, 0;
          0, 0.4*Io, 0;
          0, 0, 0.9*Io];

D23_bar = [0.45*Io, 0, 0;
           0, 1.4*Io, 0;
           0, 0, 1.2*Io];

D4_bar = [0.5*Io, 0, 0;
          0, 0.5*Io, 0;
          0, 0, 0.5*Io];

%% Step 2 - CoM kinematics and Jacobians (meters)
function T = DHcon(theta, di, ai, alpha)
    T = [cos(theta), -sin(theta)*cos(alpha), sin(theta)*sin(alpha), ai*cos(theta);
         sin(theta), cos(theta)*cos(alpha), -cos(theta)*sin(alpha), ai*sin(theta);
         0, sin(alpha), cos(alpha), di;
         0, 0, 0, 1];
end

T01 = DHcon(theta1, 0.050, 0, -sym(pi)/2);
T12 = DHcon(theta2, 0, 0.093, 0);
T23 = DHcon(theta3, 0, 0.093, 0);
T34 = DHcon(theta4, 0, 0.050, 0);

T02 = simplify(T01*T12);
T03 = simplify(T02*T23);
T04 = simplify(T03*T34);

z0 = [0; 0; 1];
z1 = T01(1:3, 3);
z2 = T02(1:3, 3);
z3 = T03(1:3, 3);

o0 = [0; 0; 0];
o1 = T01(1:3, 4);
o2 = T02(1:3, 4);
o3 = T03(1:3, 4);

% Center of mass positions in base frame {0}
oc1 = [0; 0; 0.030]; % 20 mm below frame {1}
T02C = simplify(T01 * DHcon(theta2, 0, 0.063, 0)); % 30 mm behind frame {2}
T03C = simplify(T02 * DHcon(theta3, 0, 0.063, 0)); % 30 mm behind frame {3}
T04C = simplify(T04 * [1 0 0 -0.025;
                       0 1 0  0.015;
                       0 0 1  0;
                       0 0 0  1]);

oc2 = T02C(1:3, 4);
oc3 = T03C(1:3, 4);
oc4 = T04C(1:3, 4);

% CoM linear and angular Jacobians (zero-padded for distal joints)
Jvc1 = sym(zeros(3, 4));
Jw1  = [z0, zeros(3, 3)];

Jvc2 = simplify([cross(z0, oc2-o0), cross(z1, oc2-o1), zeros(3, 2)]);
Jw2  = [z0, z1, zeros(3, 2)];

Jvc3 = simplify([cross(z0, oc3-o0), cross(z1, oc3-o1), cross(z2, oc3-o2), zeros(3, 1)]);
Jw3  = [z0, z1, z2, zeros(3, 1)];

Jvc4 = simplify([cross(z0, oc4-o0), cross(z1, oc4-o1), cross(z2, oc4-o2), cross(z3, oc4-o3)]);
Jw4  = [z0, z1, z2, z3];

%% Step 3 - Inertia matrix D(q), Coriolis matrix C(q, dq) and gravity g(q)

R01 = T01(1:3, 1:3); 
I1 = R01 * D1_bar * (R01.');

R02 = T02(1:3, 1:3); 
I2 = R02 * D23_bar * (R02.');

R03 = T03(1:3, 1:3); 
I3 = R03 * D23_bar * (R03.');

R04 = T04(1:3, 1:3); 
I4 = R04 * D4_bar * (R04.');


D1 = m1*(Jvc1.')*Jvc1 + (Jw1.')*I1*Jw1;
D2 = m2*(Jvc2.')*Jvc2 + (Jw2.')*I2*Jw2;
D3 = m3*(Jvc3.')*Jvc3 + (Jw3.')*I3*Jw3;
D4 = m4*(Jvc4.')*Jvc4 + (Jw4.')*I4*Jw4;

D_mat = simplify(D1 + D2 + D3 + D4);

% Christoffel symbols of the first kind
C_mat = sym(zeros(4, 4));
for k = 1:4
    for j = 1:4
        c_kj = sym(0);
        for i = 1:4
            c_ijk = 0.5 * (diff(D_mat(k,j), q(i)) + diff(D_mat(k,i), q(j)) - diff(D_mat(i,j), q(k)));
            c_kj = c_kj + c_ijk * dq(i);
        end
        C_mat(k, j) = simplify(c_kj);
    end
end

% Potential energy and gravity vector (gravity along -z0)
g_acc = 9.81;
P = m1*g_acc*oc1(3) + m2*g_acc*oc2(3) + m3*g_acc*oc3(3) + m4*g_acc*oc4(3);
g_vec = simplify(jacobian(P, q).');

% Function handles for fast numerical evaluation
D_func = matlabFunction(D_mat, 'Vars', {q});
C_func = matlabFunction(C_mat, 'Vars', {q, dq});
g_func = matlabFunction(g_vec, 'Vars', {q});

% Numerical check at q(0)
q0_rad = deg2rad([12.04; -81.94; 95.68; -13.74]);

disp("============== Problem 10 - Check at q(0) ==============")
D_q0_milli = round(D_func(q0_rad) * 1e3, 3) % [10^-3 kg*m^2]
g_q0_Nm = round(g_func(q0_rad), 4)          % [N*m]
g_q0_Nmm = round(g_func(q0_rad) * 1e3, 2)   % [N*mm]

%% Step 4 - Joint torques along Problem 6 quintic trajectory
% Quintic coefficients [c0, c1, c2, c3, c4, c5] for segments A-D
coeffs_A = [ 0.210138,  0.000000, 0, -0.082672,  0.039504, -0.005651;
            -1.430123,  0.000000, 0, -0.075485,  0.056614, -0.011323;
             1.669931,  0.000000, 0, -0.349502,  0.262127, -0.052425;
            -0.239808,  0.000000, 0,  0.424988, -0.318741,  0.063748];

coeffs_B = [ 0.000000, -0.180000, 0,  0.007328,  0.017004, -0.005651;
            -1.490511,  0.000000, 0,  0.006201,  0.004010, -0.001668;
             1.390329,  0.000000, 0,  0.129916, -0.069989,  0.011253;
             0.100182,  0.000000, 0, -0.136117,  0.065979, -0.009585];

coeffs_C = [-0.210138,  0.000000, 0,  0.082672, -0.039504,  0.005651;
            -1.430123,  0.069284, 0,  0.032209, -0.032817,  0.007430;
             1.669931,  0.219586, 0, -0.021764, -0.011125,  0.004970;
            -0.239808, -0.288870, 0, -0.010445,  0.043942, -0.012399];

coeffs_D = [ 0.000000,  0.180000, 0, -0.007328, -0.017004,  0.005651;
            -1.321214,  0.000000, 0, -0.136136,  0.102102, -0.020420;
             1.916022,  0.000000, 0, -0.307614,  0.230711, -0.046142;
            -0.594808,  0.000000, 0,  0.443750, -0.332812,  0.066562];

all_coeffs = {coeffs_A, coeffs_B, coeffs_C, coeffs_D};

dt = 0.01;
t_total = 0:dt:8;
tau_history = zeros(4, length(t_total));

for k = 1:length(t_total)
    t_glob = t_total(k);
    if t_glob < 2
        seg = 1; t_loc = t_glob;
    elseif t_glob < 4
        seg = 2; t_loc = t_glob - 2;
    elseif t_glob < 6
        seg = 3; t_loc = t_glob - 4;
    else
        seg = 4; t_loc = t_glob - 6;
    end

    C_seg = all_coeffs{seg};

    t_pos = [1; t_loc; t_loc^2; t_loc^3; t_loc^4; t_loc^5];
    t_vel = [0; 1; 2*t_loc; 3*t_loc^2; 4*t_loc^3; 5*t_loc^4];
    t_acc = [0; 0; 2; 6*t_loc; 12*t_loc^2; 20*t_loc^3];

    q_t = C_seg * t_pos;
    dq_t = C_seg * t_vel;
    ddq_t = C_seg * t_acc;

    % tau = D(q)*ddq + C(q,dq)*dq + g(q)
    tau_history(:, k) = D_func(q_t)*ddq_t + C_func(q_t, dq_t)*dq_t + g_func(q_t);
end

% Plot joint torques in N*mm
figure('Color', 'w', 'Position', [100, 100, 750, 480]);
plot(t_total, tau_history(1,:)*1000, 'LineWidth', 1.8, 'DisplayName', '\tau_1 (Base)'); hold on;
plot(t_total, tau_history(2,:)*1000, 'LineWidth', 1.8, 'DisplayName', '\tau_2 (Shoulder)');
plot(t_total, tau_history(3,:)*1000, 'LineWidth', 1.8, 'DisplayName', '\tau_3 (Elbow)');
plot(t_total, tau_history(4,:)*1000, 'LineWidth', 1.8, 'DisplayName', '\tau_4 (Wrist)');

set(gca, 'Color', 'w', 'XColor', 'k', 'YColor', 'k');
box on;
grid off;

xlabel('Time t [s]', 'FontWeight', 'bold', 'Color', 'k');
ylabel('Joint Torque \tau [N\cdotmm]', 'FontWeight', 'bold', 'Color', 'k');
title('Required Dynamic Joint Torques Along Problem 6 Quintic Trajectory', 'Color', 'k');

lgd = legend('Location', 'best');
set(lgd, 'TextColor', 'k', 'Color', 'w');

saveas(gcf, 'problem10_torques.png');
