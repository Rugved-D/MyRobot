%% Problem 8 - Condition number of the Jacobian along the path
% Uses the same DH convention as Problems 1-4 of the report (alpha1 = -90 deg),
% the IK from Problem 2, and the quintic trajectory from Problem 6.
% Requires MATLAB R2016b or newer (local functions at the end of a script).
clear; clc; close all;

%% Circle from Problem 3
pc = [150; 0; 120];   % mm
R  = 32;              % mm
phi = linspace(0, 2*pi, 37);

Q = zeros(37, 4);                     % 37 configurations, rad
for j = 1:37
    Q(j,:) = ik(pc + R*[0; cos(phi(j)); sin(phi(j))]);
end

%% (a) Condition number along the Problem 3 path
c6_P3 = zeros(37,1);                  % full 6x4 Jacobian
c3_P3 = zeros(37,1);                  % linear part (3x4)
for j = 1:37
    J = jacobian_e(Q(j,:));
    c6_P3(j) = cond(J);
    c3_P3(j) = cond(J(1:3,:));
end

%% (b) Rebuild the Problem 6 trajectory
knots = [1 10 19 28 37];              % MATLAB indices of j = 0, 9, 18, 27, 36
V = [0 0 0; 0 -27 0; 0 0 -27; 0 27 0; 0 0 0]';   % knot velocities, mm/s
qd = zeros(4,5);
for k = 1:5
    q  = Q(knots(k),:);
    J  = jacobian_e(q);
    Ts = fk_all(q);
    x4 = Ts{5}(1:3,1);
    % horizontal stylus: z-component of dx4/dt = (w x x4)_z = 0
    A  = [J(1:3,:); x4(2)*J(4,:) - x4(1)*J(5,:)];
    qd(:,k) = A \ [V(:,k); 0];
end

T = 2;                                % segment duration, s
M = [T^3 T^4 T^5; 3*T^2 4*T^3 5*T^4; 6*T 12*T^2 20*T^3];
coef = zeros(4,6,4);                  % (joint, c0..c5, segment)
for s = 1:4
    qa = Q(knots(s),:);  qb = Q(knots(s+1),:);
    for i = 1:4
        c0 = qa(i);  c1 = qd(i,s);
        r  = M \ [qb(i) - c0 - c1*T; qd(i,s+1) - c1; 0];
        coef(i,:,s) = [c0 c1 0 r'];
    end
end

%% (c) Condition number along the Problem 6 trajectory
N  = 100;                             % samples per segment
tt = zeros(1, 4*N+1);  c6_P6 = tt;  c3_P6 = tt;
n  = 0;
for s = 1:4
    tl = linspace(0, T, N+1);
    if s < 4, tl = tl(1:end-1); end   % avoid duplicate knot samples
    for t = tl
        q = zeros(1,4);
        for i = 1:4
            q(i) = polyval(fliplr(coef(i,:,s)), t);
        end
        J = jacobian_e(q);
        n = n + 1;
        tt(n)    = (s-1)*T + t;
        c6_P6(n) = cond(J);
        c3_P6(n) = cond(J(1:3,:));
    end
end
phi6 = tt/8*2*pi;                     % knots at t = 0,2,4,6,8 s <-> phi = 0, pi/2, ...

%% Plots
figure('Name','Problem 8');
subplot(2,1,1);
plot(phi, c6_P3, 'o', phi6, c6_P6, '-', 'LineWidth', 1.2); grid on;
xlim([0 2*pi]); xticks(0:pi/2:2*pi);
xticklabels({'0','\pi/2','\pi','3\pi/2','2\pi'});
ylabel('cond(J_e)'); title('Full 6\times4 Jacobian J_e');
legend('Problem 3 path (37 points)', 'Problem 6 trajectory', 'Location', 'best');

subplot(2,1,2);
plot(phi, c3_P3, 'o', phi6, c3_P6, '-', 'LineWidth', 1.2); grid on;
xlim([0 2*pi]); xticks(0:pi/2:2*pi);
xticklabels({'0','\pi/2','\pi','3\pi/2','2\pi'});
xlabel('\phi (rad)'); ylabel('cond(J_v)');
title('Linear part J_v (3\times4)');
saveas(gcf, 'problem8_condition.png');

%% Numbers for the report
fprintf('P3 path: cond(Je) %.1f - %.1f, cond(Jv) %.2f - %.2f\n', ...
    min(c6_P3), max(c6_P3), min(c3_P3), max(c3_P3));
fprintf('P6 path: cond(Je) %.1f - %.1f, cond(Jv) %.2f - %.2f\n', ...
    min(c6_P6), max(c6_P6), min(c3_P6), max(c3_P6));
fprintf('q3 range on P3 path: %.1f - %.1f deg\n', rad2deg(min(Q(:,3))), rad2deg(max(Q(:,3))));
for j = [1 10 19 28]
    fprintf('phi = %5.2f: cond(Je) = %.1f\n', phi(j), c6_P3(j));
end

%% ----- Local functions -----
function T = dh(theta, d, a, alpha)
T = [cos(theta) -sin(theta)*cos(alpha)  sin(theta)*sin(alpha) a*cos(theta);
     sin(theta)  cos(theta)*cos(alpha) -cos(theta)*sin(alpha) a*sin(theta);
     0           sin(alpha)             cos(alpha)            d;
     0           0                      0                     1];
end

function Ts = fk_all(q)
% Ts{1} = T_0^0, ..., Ts{5} = T_0^4
P  = [50 0 -pi/2; 0 93 0; 0 93 0; 0 50 0];   % [d a alpha], mm
Ts = cell(1,5);  Ts{1} = eye(4);
for i = 1:4
    Ts{i+1} = Ts{i} * dh(q(i), P(i,1), P(i,2), P(i,3));
end
end

function J = jacobian_e(q)
Ts = fk_all(q);
on = Ts{5}(1:3,4);
J  = zeros(6,4);
for i = 1:4
    z = Ts{i}(1:3,3);  o = Ts{i}(1:3,4);
    J(1:3,i) = cross(z, on - o);
    J(4:6,i) = z;
end
end

function q = ik(p)
% IK from Problem 2 with a horizontal stylus (theta234 = 0)
x = p(1); y = p(2); z = p(3);
q1 = atan2(y, x);
X  = sqrt(x^2 + y^2) - 50;
Y  = 50 - z;
c3 = (X^2 + Y^2 - 2*93^2) / (2*93^2);
q3 = atan2(sqrt(1 - c3^2), c3);
q2 = atan2(Y, X) - atan2(93*sin(q3), 93 + 93*cos(q3));
q4 = -q2 - q3;
q  = [q1 q2 q3 q4];
end
