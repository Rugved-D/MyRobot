clear
syms theta1 theta2 theta3 theta4 real

% === Problem 1 - Direct kinematics ===

function T = DHcon(theta, di, ai, alpha)
T = [cos(theta), -sin(theta)*cos(alpha), sin(theta)*sin(alpha), ai*cos(theta);
    sin(theta), cos(theta)*cos(alpha), -cos(theta)*sin(alpha), ai*sin(theta);
    0, sin(alpha), cos(alpha), di;
    0, 0, 0, 1];
end

T01 = DHcon(theta1, 50, 0, -sym(pi)/2);
T12 = DHcon(theta2, 0, 93, 0);
T23 = DHcon(theta3, 0, 93, 0);
T34 = DHcon(theta4, 0, 50, 0);

T02 = simplify(T01*T12); 
T03 = simplify(T02*T23);
T04 = simplify(T03*T34);

% Transformation matrix T45 doesn't follow DH convention
T45 = [1 0 0 -15;
       0 1 0 45;
       0 0 1 0;
       0 0 0 1]; 

T05 = simplify(T04*T45);

disp("============== Problem 1 ==============")
T04
T05

% === Problem 2 - Inverse kinematics ===

% q = f(x04, o04) satisfying all components of o04 and only x04(3)
function q = invKinematics(x04, o04)
    x = o04(1);
    y = o04(2);
    z = o04(3);
    k_x = x04(3); % -sin(theta2 + theta3 + theta4)

    % Base joint (theta1)
    theta1 = atan2(y, x); % Checking T04 we can see that the x and y coordinates are cos and sin theta1 multiplied by a common term.

    % Combined orientation angle (theta234)
    theta234 = atan2(-k_x, sqrt(1 - k_x^2));

    % Planar projection to wrist (subtracting 50 mm stylus and 50 mm base offset)
    X_p = sqrt(x^2 + y^2) - 50 * cos(theta234);
    Y_p = 50 - z - 50 * sin(theta234);

    % Elbow joint (theta3) via law of cosines for two 93 mm links
    c3 = (X_p^2 + Y_p^2 - 17298) / 17298; % 17298 = 2*93^2
    theta3 = atan2(sqrt(1 - c3^2), c3);

    % Shoulder (theta2) and wrist (theta4)
    theta2 = atan2(Y_p, X_p) - atan2(93*sin(theta3), 93 + 93*cos(theta3));
    theta4 = theta234 - theta2 - theta3;

    q = [theta1; theta2; theta3; theta4];
end

% === Problem 3 - Circular trajectory ===

p0c = [150; 0; 120];
R = 32;
N = 36;

q_seq = zeros(N+1, 4); % deg
q_seq_rad = zeros(N+1, 4);

for j = 0:N
    phi_j = j * (2*pi / N);

    o04_target = [p0c(1);
                  p0c(2) + R * cos(phi_j);
                  p0c(3) + R * sin(phi_j)];
    x04_target = [NaN; NaN; 0]; % only x04(3) = 0 is constrained (horizontal stylus)

    q_rad = invKinematics(x04_target, o04_target);
    q_seq_rad(j+1, :) = q_rad.';
    q_seq(j+1, :) = rad2deg(q_rad.');
end

disp("============== Problem 3 ==============")
q0_deg = round(q_seq(1, :), 2)
% First 3 and last 3 rows of Q (deg)
Q_preview = round([q_seq(1:3, :); q_seq(end-2:end, :)], 2)

% === Problem 4 - Jacobians (end-effector and camera) ===
z0 = [0; 0; 1];
z1 = T01(1:3, 3); 
z2 = T02(1:3, 3);
z3 = T03(1:3, 3);

o0 = [0; 0; 0];
o1 = T01(1:3, 4);
o2 = T02(1:3, 4);
o3 = T03(1:3, 4);
o4 = T04(1:3, 4);
o5 = T05(1:3, 4); % For camera we need to use T05 

Je = simplify([cross(z0, o4-o0), cross(z1, o4-o1), cross(z2, o4-o2), cross(z3, o4-o3);
               z0,               z1,               z2,               z3]);

Jc = simplify([cross(z0, o5-o0), cross(z1, o5-o1), cross(z2, o5-o2), cross(z3, o5-o3);
               z0,               z1,               z2,               z3]);

% Evaluate at phi = 0, pi/2, pi, 3*pi/2 (j = 0, 9, 18, 27)
idx_list = [1, 10, 19, 28];
phi_labels = ["0", "pi/2", "pi", "3*pi/2"];
q_syms = [theta1, theta2, theta3, theta4];

disp("============== Problem 4 ==============")
for k = 1:length(idx_list)
    q_val = q_seq_rad(idx_list(k), :);
    Je_num = double(subs(Je, q_syms, q_val));
    Jc_num = double(subs(Jc, q_syms, q_val));

    disp("phi = " + phi_labels(k))
    Je_eval = round(Je_num, 2)
    Jc_eval = round(Jc_num, 2)
end

%% Problem 5 - Joint velocities at phi = pi/2
q_pi2 = q_seq_rad(10, :); % j = 9 -> phi = pi/2

x04 = T04(1:3, 1);
Je_pi2 = double(subs(Je, q_syms, q_pi2));
x04_pi2 = double(subs(x04, q_syms, q_pi2));

% (x04_dot)_3 = (w x x04)_3 = R_yx*w_x - R_xx*w_y = 0
ori_row = x04_pi2(2)*Je_pi2(4, :) - x04_pi2(1)*Je_pi2(5, :);

A = [Je_pi2(1:3, :);
     ori_row];
b = [0; -3; 0; 0]; % v04 = [0; -3; 0] mm/s, (x04_dot)_3 = 0

q_dot = A \ b;

% Quick check on v04 and x04_dot
w04 = Je_pi2(4:6, :) * q_dot;
x04_dot = cross(w04, x04_pi2);

disp("============== Problem 5 ==============")
q_dot_rad_s = round(q_dot, 4)
x04_dot_check = round(x04_dot, 4)