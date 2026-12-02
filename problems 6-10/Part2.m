%  PART 2: TRAJECTORY PLANNING 
clear; clc; close all;

%% ========================================================================
%  1. TIME AND ROBOT PARAMETERS
%  ========================================================================
t_segment = 2;          % Duration of each segment [s]
num_segments = 4;       % Segments A, B, C and D
num_joints = 4;         % Four revolute joints

% Knot-point times: t=0, 2, 4, 6, 8
knot_times = [0, 2, 4, 6, 8];

%% ========================================================================
%  2. JOINT POSITIONS AT THE FIVE KNOT-POINTS
%  ========================================================================
q_0  = [12.04; -81.94;  95.68; -13.74] * (pi/180);
q_9  = [ 0.00; -85.40;  79.66;   5.74] * (pi/180);
q_18 = [-12.04; -81.94;  95.68; -13.74] * (pi/180);
q_27 = [0.00; -75.70; 109.78; -34.08] * (pi/180);
q_36 = [12.04; -81.94;  95.68; -13.74] * (pi/180);

Q_knots = [q_0, q_9, q_18, q_27, q_36];

%% ========================================================================
%  3. JACOBIAN MATRICES AND JOINT VELOCITIES
%  ========================================================================
J_0 = [-32.00,  68.46, -21.60,   0.00;
       150.00,  14.60,  -4.61,   0.00;
         0.00,-153.38,-140.34, -50.00;
         0.00,  -0.21,  -0.21,  -0.21;
         0.00,   0.98,   0.98,   0.98;
         1.00,   0.00,   0.00,   0.00];

J_9 = [  0.00, 102.00,   9.30,   0.00;
       150.00,   0.00,   0.00,   0.00;
         0.00,-150.00,-142.53, -50.00;
         0.00,  -1.00,  -1.00,  -1.00;
         0.00,   0.00,   0.00,   0.00;
         1.00,   0.00,   0.00,   0.00];

J_18 = [32.00,  68.46, -21.60,   0.00;
        150.00, -14.60,   4.61,   0.00;
          0.00,-153.38,-140.34, -50.00;
          0.00,   0.21,   0.21,   0.21;
          0.00,   0.98,   0.98,   0.98;
          1.00,   0.00,   0.00,   0.00];

J_27 = [  0.00,  38.00, -52.12,   0.00;
        150.00,   0.00,   0.00,   0.00;
          0.00,-150.00,-127.02, -50.00;
          0.00,   1.00,   1.00,   1.00;
          0.00,   0.00,   0.00,   0.00;
          1.00,   0.00,   0.00,   0.00];

% Cartesian velocities at the five knot points
v_cart_0  = [0;  0;   0; 0; 0; 0];
v_cart_9  = [0; -27;  0; 0; 0; 0];
v_cart_18 = [0;  0; -27; 0; 0; 0];
v_cart_27 = [0; 27;  0; 0; 0; 0];
v_cart_36 = [0;  0;   0; 0; 0; 0];

% Solve using translational velocity and horizontal-orientation constraints.
% The angular velocity around Z is not constrained.
q_dot_0  = J_0(1:5,:)  \ v_cart_0(1:5);
q_dot_9  = J_9(1:5,:)  \ v_cart_9(1:5);
q_dot_18 = J_18(1:5,:) \ v_cart_18(1:5);
q_dot_27 = J_27(1:5,:) \ v_cart_27(1:5);
q_dot_36 = J_0(1:5,:)  \ v_cart_36(1:5);

V_knots = [q_dot_0, q_dot_9, q_dot_18, q_dot_27, q_dot_36];
A_knots = zeros(4, 5); 

%% ========================================================================
%  4. QUINTIC POLYNOMIAL INTERPOLATION - PROBLEM 6
%  ========================================================================
Coeffs = zeros(num_segments, num_joints, 6);
T = t_segment;
M = [T^3,       T^4,        T^5;
     3*T^2,     4*T^3,      5*T^4;
     6*T,       12*T^2,     20*T^3];

for seg = 1:num_segments
    for joint = 1:num_joints
        q_init = Q_knots(joint, seg);
        v_init = V_knots(joint, seg);
        a_init = A_knots(joint, seg);
        
        q_final = Q_knots(joint, seg+1);
        v_final = V_knots(joint, seg+1);
        a_final = A_knots(joint, seg+1);
        
        c0 = q_init;
        c1 = v_init;
        c2 = a_init / 2; 
        
        B_coeff = [q_final - (c0 + c1*T + c2*T^2);
                   v_final - (c1 + 2*c2*T);
                   a_final - 2*c2];
               
        C_rem = M \ B_coeff;
        Coeffs(seg, joint, :) = reshape([c0, c1, c2, C_rem(1), C_rem(2), C_rem(3)], 1, 1, 6);
    end
end

%% ========================================================================
%  5. TRAJECTORY EVALUATION AND RECONSTRUCTION - PROBLEM 7
%  ========================================================================
dt = 0.01;
t_total = 0:dt:8;
num_samples = length(t_total);
Q_trajectory = zeros(num_joints, num_samples);
P_actual = zeros(3, num_samples);

for k = 1:num_samples
    t = t_total(k);
    if t < 2
        seg = 1; t_local = t;
    elseif t < 4
        seg = 2; t_local = t - 2;
    elseif t < 6
        seg = 3; t_local = t - 4;
    else
        seg = 4; t_local = t - 6;
    end
    
    for joint = 1:num_joints
        c = squeeze(Coeffs(seg, joint, :));
        Q_trajectory(joint, k) = c(1) + c(2)*t_local + c(3)*t_local^2 + ...
                                 c(4)*t_local^3 + c(5)*t_local^4 + c(6)*t_local^5;
    end
    
    q1 = Q_trajectory(1, k);
    q2 = Q_trajectory(2, k);
    q3 = Q_trajectory(3, k);
    q4 = Q_trajectory(4, k);
    
    c1 = cos(q1); s1 = sin(q1);
    c2 = cos(q2); s2 = sin(q2);
    c23 = cos(q2 + q3); s23 = sin(q2 + q3);
    c234 = cos(q2 + q3 + q4); s234 = sin(q2 + q3 + q4);
    
    px = c1 * (50*c234 + 93*c23 + 93*c2);
    py = s1 * (50*c234 + 93*c23 + 93*c2);
    pz = 50 - 93*s2 - 93*s23 - 50*s234;
    
    P_actual(:, k) = [px; py; pz];
end

%% ========================================================================
%  6. GEOMETRIC TRACKING ERROR AND PLOTS
%  ========================================================================
phi = linspace(0, 2*pi, 200);
P_ideal = [150 * ones(1, length(phi));
           32 * cos(phi);
           120 + 32 * sin(phi)];

r_actual = hypot(P_actual(2,:), P_actual(3,:) - 120);
plane_error = P_actual(1,:) - 150;
radial_error = r_actual - 32;
distance_to_circle = hypot(plane_error, radial_error);

figure('Name', 'Problem 7: Actual vs Ideal Trajectory');
plot3(P_ideal(1,:), P_ideal(2,:), P_ideal(3,:), 'r--', 'LineWidth', 2); hold on;
plot3(P_actual(1,:), P_actual(2,:), P_actual(3,:), 'b-', 'LineWidth', 1.5);
grid on; axis equal; xlabel('X [mm]'); ylabel('Y [mm]'); zlabel('Z [mm]');
title('Actual End-Effector Trajectory vs Ideal Circle');
legend('Ideal Circular Trajectory', 'Actual Quintic Trajectory', 'Location', 'best');
view(45, 20);

