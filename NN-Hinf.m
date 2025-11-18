% -------------------------------------------------------------------------
% === TABLE OF CONTENTS  ===
% -------------------------------------------------------------------------
%
% Line 50: Main_HINFNN_Analysis (Main Function)
%    - Main entry point. Runs training and analysis.
%
% ---
%
% Line 100: Train_HINF_NN (Training Controller)
%    - Sets up and executes the H-infinity NN training loop.
%
% ---
%
% Line 153: Run_Training_Episode_HINF (Training Simulation Loop)
%    - Simulates one episode with 12-state dynamics.
%    - Gathers state and target control pairs for HINF-NN training.
%
% ---
%
% Line 357: Run_All_Analysis (Analysis Loop)
%    - Runs the 6 analysis cases.
%    - Generates 3D Trajectory Plots (Figure 1).
%
% ---
%
% Line 412: Run_Analysis_Simulation_HINF (Analysis Simulation Loop)
%    - Simulates one episode for analysis using the learned HINF-NN policy.
%
% ---
%
% Line 595: Helper Functions (Riccati, NN, Trajectory, Dynamics, Plotting)
%    - Line 595: initializeRiccatiParameters: Initializes LQR/H-inf parameters.
%    - Line 609: updateRiccatiSolution: Updates Riccati solution (periodically).
%    - Line 622: calculateRiccatiControl: Calculates LQR/H-inf control input.
%    - Line 631: solveRiccati: Solves the Algebraic Riccati Equation (CARE).
%    - Line 677: trainDirectNeuralNetwork: NN backpropagation (Direct Training).
%    - Line 707: trueNeuralNetworkForward: NN forward pass.
%    - Line 713: NN_Normalize_State: Normalizes the NN input state vector (13-dim).
%    - Line 725: Euler_Rate_Matrix: Calculates the Euler angle rate matrix (E).
%    - Line 733: Generate_Trajectory: Creates reference trajectories (with Yaw ref).
%    - Line 781: Generate_Payload_Events: Creates payload events.
%    - Line 792: Display_Results: Prints final results to console.
%
% -------------------------------------------------------------------------

function Main_HINFNN_Analysis()
    
    % Ensure a clean slate
    clear; close all; clc;
    rng('default'); 
    
    fprintf('=== 3D Quadcopter H-infinity NN Adaptive Controller  ===\n');
    
    % --- Step 1: Training Enhancement ---
    
    fprintf('\n(1) Starting Training Phase...\n');
    
    [HINF_NN_params, riccati_params] = Train_HINF_NN(); 
    
    fprintf('\nTraining completed. HINF-NN Adaptive Controller is ready.\n');
    
    % --- Step 2: Analysis Setup ---
    analysis_cases = struct('case_id', {}, 'traj_choice', {}, 'payload_events', {}, 'payload_description', {});
    
    analysis_cases(1) = struct('case_id', 1, 'traj_choice', 1, 'payload_events', 0, 'payload_description', 'No Payload');
    analysis_cases(2) = struct('case_id', 2, 'traj_choice', 2, 'payload_events', 0, 'payload_description', 'No Payload');
    analysis_cases(3) = struct('case_id', 3, 'traj_choice', 3, 'payload_events', 0, 'payload_description', 'No Payload');
    
    analysis_cases(4) = struct('case_id', 4, 'traj_choice', 1, 'payload_events', 4, 'payload_description', '4 Payload Events');
    analysis_cases(5) = struct('case_id', 5, 'traj_choice', 2, 'payload_events', 4, 'payload_description', '4 Payload Events');
    analysis_cases(6) = struct('case_id', 6, 'traj_choice', 3, 'payload_events', 4, 'payload_description', '4 Payload Events');
    
    % --- Step 3: Run Analysis ---
    fprintf('\n(2) Starting 6-Case Performance Analysis...\n');
    results_table = Run_All_Analysis(HINF_NN_params, riccati_params, analysis_cases);
    
    fprintf('\n(3) Analysis Complete. HINF-NN Implementation Ready.\n');
    
    % --- Step 4: Display Results ---
    Display_Results(results_table);
    
end

%--------------------------------------------------------------------------
%  H-INFINITY NN TRAINING FUNCTION 
%--------------------------------------------------------------------------
function [HINF_NN_params, riccati_params] = Train_HINF_NN() 
    
    rng(42); 
    
    num_episodes = 50; 
    duration = 40;
    
    % Neural Network Architecture (Input: Error, V, Integral, Mass Ratio, Wind = 3+3+3+1+3 = 13)
    nn_config.input_size = 13; 
    nn_config.hidden_size = 32; 
    nn_config.output_size = 3;  % Output is the 3D linear acceleration correction U_NN
    
    % Initialize neural network weights
    HINF_NN_params.W1 = randn(nn_config.hidden_size, nn_config.input_size) * 0.1;
    HINF_NN_params.b1 = zeros(nn_config.hidden_size, 1);
    HINF_NN_params.W2 = randn(nn_config.output_size, nn_config.hidden_size) * 0.1;
    HINF_NN_params.b2 = zeros(nn_config.output_size, 1);
    
    % Training parameters
    learning_rate = 0.0005; 
    dt = 0.01;
    
    % Initialize Riccati equation parameters
    riccati_params = initializeRiccatiParameters(); 
    
     
     
    
    for episode = 1:num_episodes
        traj_type = mod(episode-1, 3) + 1;
        use_payload = (episode > 5);
        num_payload_events = randi([0, 2]);
        
        % Run episode to generate training data 
        [training_data] = Run_Training_Episode_HINF(...
            HINF_NN_params, riccati_params, traj_type, use_payload, num_payload_events, ...
            nn_config, dt, duration);
        
        % Train neural network 
        if ~isempty(training_data)
            HINF_NN_params = trainDirectNeuralNetwork(training_data, ...
                HINF_NN_params, learning_rate, nn_config);
        end
        
        % Update Riccati solution periodically
        if mod(episode, 3) == 0
            riccati_params = updateRiccatiSolution(riccati_params, HINF_NN_params);
        end
        
    end
end

%--------------------------------------------------------------------------
%  MAIN SIMULATION LOOP (HINF-NN TRAINING) - 12 State Dynamics
%--------------------------------------------------------------------------
function [training_data] = Run_Training_Episode_HINF(...
    NN_params, riccati_params, traj_type, use_payload, num_payload_events, ...
    nn_config, dt, duration)
    
    steps = round(duration / dt);
    
    % System parameters
    m_nominal = 0.5; g = 9.81; m_current = m_nominal; kd_linear = [0.1; 0.1; 0.1];
    sys_params.I_x = 8e-3; sys_params.I_y = 8e-3; sys_params.I_z = 15e-3; sys_params.kd_angular = [0.05; 0.05; 0.05];
    MAX_ANGLE_RAD = 1.05; % ~60 degrees
    K_omega_P = 3.0; 
    
    motor_params.cT = 1.984e-7;      % Thrust coefficient N/RPM^2
    motor_params.cM = 3.733e-9;      % Torque coefficient N.m/RPM^2
    motor_params.d = 0.223;          % Arm length m
    motor_params.g = g;
    
    cT = motor_params.cT;
    cM = motor_params.cM;
    d_comp = motor_params.d * cT / sqrt(2);

    A_mixer = [
        cT, cT, cT, cT;
        d_comp, -d_comp, -d_comp, d_comp;
        d_comp, d_comp, -d_comp, -d_comp;
        cM, -cM, cM, -cM
    ];
    
    % Inner-Loop Angular PID gains
    angular_pid_gains.P = [10; 10; 10]; angular_pid_gains.I = [0.1; 0.1; 0.1]; angular_pid_gains.D = [5; 5; 5];
    
    % Noise parameters
    sensor_noise_std = 0.02; wind_gust_std = 1.0; 
    
    % Generate trajectory
    [ref_position, ~, psi_ref, ~] = Generate_Trajectory(traj_type, duration, dt, steps);
    
    % Initialize 12-state system
    position = zeros(3, steps); velocity = zeros(3, steps);
    attitude = zeros(3, steps); angular_velocity = zeros(3, steps); 
    
    % Payload events
    if use_payload && num_payload_events > 0
        payload_events = Generate_Payload_Events(duration, num_payload_events, (0:steps-1) * dt);
    else
        payload_events = struct('event_mask', false(1, steps));
    end
    
    % Fixed Outer-Loop PID gains (Used as the base controller)
    linear_pid_gains.x = [5.0, 0.8, 2.0]; linear_pid_gains.y = [5.0, 0.8, 2.0]; linear_pid_gains.z = [6.0, 1.0, 2.5];
    
    % Controller states
    integral_error_pos = zeros(3, 1); prev_error_pos = zeros(3, 1);
    integral_error_omega = zeros(3, 1); prev_error_omega = zeros(3, 1);
    
    training_data = struct('state', {}, 'target_control', {});
    
    for step = 2:steps
        % Handle payload events
        if use_payload && payload_events.event_mask(step)
            m_change = 0.3 * m_nominal;
            if m_current == m_nominal
                m_current = m_nominal + m_change;
            else
                m_current = m_nominal;
            end
            % Update effective inertia due to mass change
            sys_params.I_x = 8e-3 * (m_current/m_nominal); sys_params.I_y = 8e-3 * (m_current/m_nominal);
        end
        
        current_ref = ref_position(:, step);
        observed_position = position(:, step-1) + sensor_noise_std * randn(3,1);
        observed_velocity = velocity(:, step-1);
        current_error_pos = current_ref - observed_position;
        
        % Wind disturbance
        wind_disturbance = wind_gust_std * randn(3,1);
        
        %  state for H-infinity training (13-dim)
        integral_error_pos = integral_error_pos + current_error_pos * dt;
        integral_error_pos = max(-2, min(2, integral_error_pos));
        state_vector = [current_error_pos; observed_velocity; integral_error_pos; m_current/m_nominal; wind_disturbance];
        normalized_state = NN_Normalize_State(state_vector);
        
        % --- 1. Outer Loop: (Linear Control) ---
        derivative_pos = (current_error_pos - prev_error_pos) / dt;
        u_pid = [linear_pid_gains.x(1) * current_error_pos(1) + linear_pid_gains.x(2) * integral_error_pos(1) + linear_pid_gains.x(3) * derivative_pos(1);
                 linear_pid_gains.y(1) * current_error_pos(2) + linear_pid_gains.y(2) * integral_error_pos(2) + linear_pid_gains.y(3) * derivative_pos(2);
                 linear_pid_gains.z(1) * current_error_pos(3) + linear_pid_gains.z(2) * integral_error_pos(3) + linear_pid_gains.z(3) * derivative_pos(3)];
        
        % Calculate Riccati control
        u_riccati = calculateRiccatiControl(state_vector, riccati_params);
        target_control = 0.05 * u_riccati(1:3); % This is the target signal for the NN
        
        % Calculate U_NN 
        u_nn_aug = trueNeuralNetworkForward(normalized_state, NN_params, nn_config);
        
        % U_combined is the DESIRED LINEAR ACCELERATION (in m/s^2)
        U_combined = u_pid + u_nn_aug; 
        
        % --- 2. Attitude Generation & Desired Angular Rate Command (Non-Singular) ---
        F_total_desired_Z = m_current * (g + U_combined(3));
        F_total_desired_X = m_current * U_combined(1);
        F_total_desired_Y = m_current * U_combined(2);
        
        phi_d_raw = F_total_desired_Y / F_total_desired_Z; 
        theta_d_raw = -F_total_desired_X / F_total_desired_Z;
        
        % Apply Constraint
        phi_d = max(-MAX_ANGLE_RAD, min(MAX_ANGLE_RAD, phi_d_raw)); 
        theta_d = max(-MAX_ANGLE_RAD, min(MAX_ANGLE_RAD, theta_d_raw));
        
        % Use trajectory-generated yaw reference
        if step <= length(psi_ref)
            psi_d = psi_ref(step); 
        else
            psi_d = psi_ref(end); 
        end
        
        attitude_desired = [phi_d; theta_d; psi_d];
        current_attitude = attitude(:, step-1);
        current_angular_velocity = angular_velocity(:, step-1);
        
        % Calculate DESIRED Angular Velocity
        current_error_attitude = attitude_desired - current_attitude;
        current_error_attitude(3) = atan2(sin(current_error_attitude(3)), cos(current_error_attitude(3))); % Wrap yaw error
        
        angular_velocity_desired = K_omega_P * current_error_attitude;
        
        % --- 3. Inner Loop: Angular Rate PID (Controls Torques M) ---
        desired_angular_velocity = angular_velocity_desired;
        current_error_omega = desired_angular_velocity - current_angular_velocity;
        
        integral_error_omega = integral_error_omega + current_error_omega * dt;
        derivative_omega = (current_error_omega - prev_error_omega) / dt;
        
        M_cmd = angular_pid_gains.P .* current_error_omega + ...
                angular_pid_gains.I .* integral_error_omega + ...
                angular_pid_gains.D .* derivative_omega;
        
        M = M_cmd; % Direct moment command
        
        % --- 4. Angular Dynamics Update  ---
        omega = current_angular_velocity;
        I = diag([sys_params.I_x, sys_params.I_y, sys_params.I_z]);
        
        angular_acceleration = I \ ( M - cross(omega, I * omega) - sys_params.kd_angular .* omega );
        
        angular_velocity(:, step) = angular_velocity(:, step-1) + angular_acceleration * dt;
        attitude_dot = Euler_Rate_Matrix(current_attitude) * angular_velocity(:, step);
        attitude(:, step) = current_attitude + attitude_dot * dt;
        
        % --- 5. Linear Dynamics Update (Preserves Linear Tracking) ---
        acceleration = zeros(3, 1);
        
        F_total_actual = F_total_desired_Z; %  
        
        % linear acceleration model
        thrust_cmd = [U_combined(1:2) * m_current; F_total_actual]; 
        acceleration(1:2) = thrust_cmd(1:2) / m_current - kd_linear(1:2) .* velocity(1:2, step-1) / m_current + wind_disturbance(1:2);
        acceleration(3) = (thrust_cmd(3) - m_current*g) / m_current - kd_linear(3) * velocity(3, step-1) / m_current + wind_disturbance(3);
        
        velocity(:, step) = velocity(:, step-1) + acceleration * dt;
        position(:, step) = position(:, step-1) + velocity(:, step) * dt;
        
        % Store experience for direct training
        training_data(end+1) = struct('state', normalized_state, 'target_control', target_control);
        
        prev_error_pos = current_error_pos;
        prev_error_omega = current_error_omega; 
    end
end

%--------------------------------------------------------------------------
%  ANALYSIS FUNCTIONS 
%--------------------------------------------------------------------------
function results_table = Run_All_Analysis(NN_params, riccati_params, analysis_cases)
    
    dt = 0.01; duration = 40; steps = round(duration / dt); time = (0:steps-1) * dt;
    results = cell(length(analysis_cases), 8); result_idx = 1;
    
    figure_handle = figure('Position', [50, 50, 1500, 800], 'Color', 'w'); 
    t = tiledlayout(2, 3, 'Padding', 'tight', 'TileSpacing', 'tight');
    title(t, 'Quadcopter Trajectory Tracking (HINF-NN Adaptive Controller) Analysis'); 
    
    for i = 1:length(analysis_cases)
        current_case = analysis_cases(i);
        
        [position, ref_position, tracking_error, mass_history, traj_name, metrics] = ...
            Run_Analysis_Simulation_HINF(NN_params, current_case.traj_choice, ...
            current_case.payload_events, duration, dt, steps, time);
        
        % Plotting 
        ax = nexttile; 
        set(ax, 'Color', 'w'); 
        
        plot3(ref_position(1,:), ref_position(2,:), ref_position(3,:), 'r--', 'LineWidth', 2, 'DisplayName', 'Reference');
        hold on;
        plot3(position(1,:), position(2,:), position(3,:), 'b-', 'LineWidth', 1, 'DisplayName', 'HINF-NN');
        
        if current_case.payload_events > 0
            change_indices = find(mass_history(2:end) ~= mass_history(1:end-1)) + 1;
            scatter3(position(1, change_indices), position(2, change_indices), ...
                     position(3, change_indices), 50, 'k', 'filled', 'DisplayName', 'Payload Change');
        end
        
        title(sprintf('Case %d: %s (%s)', current_case.case_id, traj_name, current_case.payload_description));
        xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');
        grid on; axis equal; view(45, 30);
        
        if i == 6
            legend('Location', 'bestoutside');
        end
        
        % Store results
        results{result_idx, 1} = traj_name;
        results{result_idx, 2} = 'Fixed PID + HINF-NN';
        results{result_idx, 3} = metrics.rms_error;
        results{result_idx, 4} = metrics.accuracy;
        results{result_idx, 5} = metrics.overshoot;
        results{result_idx, 6} = metrics.settling_time;
        results{result_idx, 7} = metrics.control_effort;
        results{result_idx, 8} = current_case.payload_description;
        
        result_idx = result_idx + 1;
    end
    
    colNames = {'Trajectory', 'Controller', 'RMS_Error_m', 'Accuracy_Perc', 'Overshoot_Oscillations', 'Settling_Time_s', 'Control_Effort_N2s', 'Payload_Condition'};
    results_table = cell2table(results, 'VariableNames', colNames);
end

function [position, ref_position, tracking_error, mass_history, traj_name, metrics] = ...
    Run_Analysis_Simulation_HINF(NN_params, traj_choice, num_payload_events, duration, dt, steps, time)
    
    % System parameters
    m_nominal = 0.5; g = 9.81; m_current = m_nominal; kd_linear = [0.1; 0.1; 0.1];
    sys_params.I_x = 8e-3; sys_params.I_y = 8e-3; sys_params.I_z = 15e-3; sys_params.kd_angular = [0.05; 0.05; 0.05];
    MAX_ANGLE_RAD = 1.05; 
    K_omega_P = 3.0; 
    
    % Inner-Loop Angular PID gains (Fixed)
    angular_pid_gains.P = [10; 10; 10]; angular_pid_gains.I = [0.1; 0.1; 0.1]; angular_pid_gains.D = [5; 5; 5];

    nn_config.input_size = 13; nn_config.hidden_size = 32; nn_config.output_size = 3;
    
    % Noise (High for Robustness Test)
    sensor_noise_std = 0.05; 
    wind_gust_std = 1.0; 
    
    % Trajectory
    [ref_position, ~, psi_ref, traj_name] = Generate_Trajectory(traj_choice, duration, dt, steps);
    
    % Payload events
    payload_events = Generate_Payload_Events(duration, num_payload_events, time);
    
    % Initialize 12-state system
    position = zeros(3, steps); velocity = zeros(3, steps);
    attitude = zeros(3, steps); angular_velocity = zeros(3, steps);
    tracking_error = zeros(3, steps);
    mass_history = zeros(1, steps);
    mass_history(1) = m_current;
    
    % Fixed Outer-Loop PID gains (Used as the base controller)
    linear_pid_gains.x = [5.0, 0.8, 2.0]; linear_pid_gains.y = [5.0, 0.8, 2.0]; linear_pid_gains.z = [6.0, 1.0, 2.5];
    
    % Controller states
    integral_error_pos = zeros(3, 1); prev_error_pos = zeros(3, 1);
    integral_error_omega = zeros(3, 1); prev_error_omega = zeros(3, 1);
    
    total_control_effort = 0; max_error_at_event = 0;

    w_squared_history = zeros(4, steps);

    for step = 2:steps
        % ... (Payload event handling, State, HINF Policy... no changes) ...

        % Handle payload events
        is_event_step = false;
        if payload_events.event_mask(step)
            m_change = 0.3 * m_nominal;
            if m_current == m_nominal
                m_current = m_nominal + m_change;
            else
                m_current = m_nominal;
            end
            sys_params.I_x = 8e-3 * (m_current/m_nominal); 
            sys_params.I_y = 8e-3 * (m_current/m_nominal);
            is_event_step = true;
        end
        mass_history(step) = m_current;
        
        % Get current state
        current_ref = ref_position(:, step);
        observed_position = position(:, step-1) + sensor_noise_std * randn(3,1);
        observed_velocity = velocity(:, step-1);
        current_error_pos = current_ref - observed_position;
        tracking_error(:, step) = current_error_pos;
        
        if is_event_step
            max_error_at_event = max(max_error_at_event, norm(current_error_pos));
        end
        
        % Wind disturbance
        wind_disturbance = wind_gust_std * randn(3,1);
        
        % Extended state for H-infinity policy (13-dim)
        integral_error_pos = integral_error_pos + current_error_pos * dt;
        integral_error_pos = max(-2, min(2, integral_error_pos));
        state_vector = [current_error_pos; observed_velocity; integral_error_pos; m_current/m_nominal; wind_disturbance];
        normalized_state = NN_Normalize_State(state_vector);
        
        % --- 1. Outer Loop: Fixed PID + HINF-NN (Linear Control) ---
        derivative_pos = (current_error_pos - prev_error_pos) / dt;
        u_pid = [linear_pid_gains.x(1) * current_error_pos(1) + linear_pid_gains.x(2) * integral_error_pos(1) + linear_pid_gains.x(3) * derivative_pos(1);
                 linear_pid_gains.y(1) * current_error_pos(2) + linear_pid_gains.y(2) * integral_error_pos(2) + linear_pid_gains.y(3) * derivative_pos(2);
                 linear_pid_gains.z(1) * current_error_pos(3) + linear_pid_gains.z(2) * integral_error_pos(3) + linear_pid_gains.z(3) * derivative_pos(3)];
        
        % HINF-NN augmentation
        u_nn_aug = trueNeuralNetworkForward(normalized_state, NN_params, nn_config);
        
        % U_combined is the DESIRED LINEAR ACCELERATION (in m/s^2)
        U_combined = u_pid + u_nn_aug; 
        
        % Total Control Effort (using the magnitude of the linear acceleration command U)
        total_control_effort = total_control_effort + norm(U_combined)^2 * dt;

        % --- 2. Attitude Generation & Desired Angular Rate Command (Non-Singular) ---
        F_total_desired_Z = m_current * (g + U_combined(3));
        F_total_desired_X = m_current * U_combined(1);
        F_total_desired_Y = m_current * U_combined(2);
        
        phi_d_raw = F_total_desired_Y / F_total_desired_Z; 
        theta_d_raw = -F_total_desired_X / F_total_desired_Z;
        
        phi_d = max(-MAX_ANGLE_RAD, min(MAX_ANGLE_RAD, phi_d_raw)); 
        theta_d = max(-MAX_ANGLE_RAD, min(MAX_ANGLE_RAD, theta_d_raw));
        
        % Use trajectory-generated yaw reference
        if step <= length(psi_ref)
            psi_d = psi_ref(step); 
        else
            psi_d = psi_ref(end); 
        end
        
        attitude_desired = [phi_d; theta_d; psi_d];
        current_attitude = attitude(:, step-1);
        current_angular_velocity = angular_velocity(:, step-1);
        
        % Calculate DESIRED Angular Velocity
        current_error_attitude = attitude_desired - current_attitude;
        current_error_attitude(3) = atan2(sin(current_error_attitude(3)), cos(current_error_attitude(3))); 
        
        angular_velocity_desired = K_omega_P * current_error_attitude;
        
        % --- 3. Inner Loop: Angular Rate PID (Controls Torques M) ---
        current_error_omega = angular_velocity_desired - current_angular_velocity;
        
        integral_error_omega = integral_error_omega + current_error_omega * dt;
        derivative_omega = (current_error_omega - prev_error_omega) / dt;
        
        M_cmd = angular_pid_gains.P .* current_error_omega + ...
                angular_pid_gains.I .* integral_error_omega + ...
                angular_pid_gains.D .* derivative_omega;
        
        M = M_cmd; % Direct moment command
        F_total_actual = F_total_desired_Z; % Direct thrust command
        
        % --- 4. Angular Dynamics Update ---
        % (This simulation is still driven by the SIMPLIFIED model)
        omega = current_angular_velocity;
        I = diag([sys_params.I_x, sys_params.I_y, sys_params.I_z]);
        
        angular_acceleration = I \ ( M - cross(omega, I * omega) - sys_params.kd_angular .* omega );
        
        angular_velocity(:, step) = angular_velocity(:, step-1) + angular_acceleration * dt;
        attitude_dot = Euler_Rate_Matrix(current_attitude) * angular_velocity(:, step);
        attitude(:, step) = current_attitude + attitude_dot * dt;
        
        % --- 5. Linear Dynamics Update ---
        acceleration = zeros(3, 1);
        
        thrust_cmd = [U_combined(1:2) * m_current; F_total_actual]; 
        acceleration(1:2) = thrust_cmd(1:2) / m_current - kd_linear(1:2) .* velocity(1:2, step-1) / m_current + wind_disturbance(1:2);
        acceleration(3) = (thrust_cmd(3) - m_current*g) / m_current - kd_linear(3) * velocity(3, step-1) / m_current + wind_disturbance(3);
        
        velocity(:, step) = velocity(:, step-1) + acceleration * dt;
        position(:, step) = position(:, step-1) + velocity(:, step) * dt;
        
        prev_error_pos = current_error_pos;
        prev_error_omega = current_error_omega;
    end
    
    % === MOTOR/PROP PARAMETERS ===
    motor_params.cT = 1.984e-7;      % Thrust coefficient N/RPM^2
    motor_params.cM = 3.733e-9;      % Torque coefficient N.m/RPM^2
    motor_params.d = 0.223;          % Arm length m
    motor_params.g = g;

    % Pre-calculate components
    cT = motor_params.cT;
    cM = motor_params.cM;
    d_comp = motor_params.d * cT / sqrt(2);

    A_mixer = [
        cT, cT, cT, cT;
        d_comp, -d_comp, -d_comp, d_comp;
        d_comp, d_comp, -d_comp, -d_comp;
        cM, -cM, cM, -cM
    ];

    % === START: MODIFICATION ===
    % Calculate the inverse to find w^2 from [T; tau_x; tau_y; tau_z]
    A_mixer_inv = pinv(A_mixer);
    
    
    integral_error_pos = zeros(3, 1); prev_error_pos = zeros(3, 1);
    integral_error_omega = zeros(3, 1); prev_error_omega = zeros(3, 1);
    m_current = m_nominal; % Reset mass for calculation
    
    for step = 2:steps
        % Re-check payload
        if payload_events.event_mask(step)
            if m_current == m_nominal
                m_current = m_nominal + 0.3 * m_nominal;
            else
                m_current = m_nominal;
            end
        end

        % Get error from saved data
        current_error_pos = tracking_error(:, step);
        
        % --- 1. Re-calculate U_combined ---
        integral_error_pos = integral_error_pos + current_error_pos * dt;
        integral_error_pos = max(-2, min(2, integral_error_pos));
        derivative_pos = (current_error_pos - prev_error_pos) / dt;

        u_pid = [linear_pid_gains.x(1) * current_error_pos(1) + linear_pid_gains.x(2) * integral_error_pos(1) + linear_pid_gains.x(3) * derivative_pos(1);
                 linear_pid_gains.y(1) * current_error_pos(2) + linear_pid_gains.y(2) * integral_error_pos(2) + linear_pid_gains.y(3) * derivative_pos(2);
                 linear_pid_gains.z(1) * current_error_pos(3) + linear_pid_gains.z(2) * integral_error_pos(3) + linear_pid_gains.z(3) * derivative_pos(3)];
        
        % This part is a bit of a guess as we don't have the exact state
        % This shows the difficulty of this "shadow" calculation
        state_vector = [current_error_pos; velocity(:, step-1); integral_error_pos; m_current/m_nominal; zeros(3,1)];
        normalized_state = NN_Normalize_State(state_vector);
        u_nn_aug = trueNeuralNetworkForward(normalized_state, NN_params, nn_config);
        U_combined = u_pid + u_nn_aug; 

        % --- 2. Re-calculate T and M_cmd ---
        F_total_desired_Z = m_current * (g + U_combined(3));
        F_total_desired_X = m_current * U_combined(1);
        F_total_desired_Y = m_current * U_combined(2);
        
        phi_d_raw = F_total_desired_Y / F_total_desired_Z; 
        theta_d_raw = -F_total_desired_X / F_total_desired_Z;
        
        phi_d = max(-MAX_ANGLE_RAD, min(MAX_ANGLE_RAD, phi_d_raw)); 
        theta_d = max(-MAX_ANGLE_RAD, min(MAX_ANGLE_RAD, theta_d_raw));
        psi_d = psi_ref(step); 
        
        attitude_desired = [phi_d; theta_d; psi_d];
        current_attitude = attitude(:, step-1);
        current_angular_velocity = angular_velocity(:, step-1);
        
        current_error_attitude = attitude_desired - current_attitude;
        current_error_attitude(3) = atan2(sin(current_error_attitude(3)), cos(current_error_attitude(3)));
        angular_velocity_desired = K_omega_P * current_error_attitude;
        
        current_error_omega = angular_velocity_desired - current_angular_velocity;
        integral_error_omega = integral_error_omega + current_error_omega * dt;
        derivative_omega = (current_error_omega - prev_error_omega) / dt;
        
        M_cmd = angular_pid_gains.P .* current_error_omega + ...
                angular_pid_gains.I .* integral_error_omega + ...
                angular_pid_gains.D .* derivative_omega;
        
        U_vector = [F_total_desired_Z; M_cmd(1); M_cmd(2); M_cmd(3)];
        w_squared_history(:, step) = A_mixer_inv * U_vector;
        
        % Update prev states for next loop
        prev_error_pos = current_error_pos;
        prev_error_omega = current_error_omega;
    end
    
    % -----------------------------
    
    % Performance metrics
    error_3d = vecnorm(tracking_error);
    rms_error = sqrt(mean(error_3d(2:end).^2)); % Exclude first zero entry
    steps_tracked = steps - 1;
    tracking_accuracy = sum(error_3d(2:end) < 0.175) / steps_tracked * 100;
    error_variance_measure = var(error_3d(floor(steps/2):end));
    
    max_ref_dist = max(vecnorm(ref_position(:, 1:floor(steps/4))));
    settling_threshold = 0.1 * max_ref_dist;
    settling_time_s = duration;
    
    for t_idx = 1:floor(steps/4)
        if all(error_3d(t_idx:floor(steps/4)) < settling_threshold)
            settling_time_s = time(t_idx);
            break;
        end
    end
    
    metrics.rms_error = rms_error;
    if num_payload_events > 0
        metrics.overshoot = max_error_at_event;
    else
        metrics.overshoot = error_variance_measure;
    end
    metrics.accuracy = tracking_accuracy;
    metrics.settling_time = settling_time_s;
    metrics.control_effort = total_control_effort;
end
%--------------------------------------------------------------------------
%  HELPER FUNCTIONS (Riccati, NN, Trajectory, Dynamics, Plotting) 
%--------------------------------------------------------------------------
function riccati_params = initializeRiccatiParameters()
    n_states = 6;
    A = [zeros(3), eye(3); zeros(3), -diag([0.1, 0.1, 0.1])];
    A = A - 0.5 * eye(n_states); B = [zeros(3); eye(3)]; G = [zeros(3); eye(3)];
    Q = diag([50, 50, 50, 10, 10, 10]); R = diag([0.1, 0.1, 0.1]); gamma = 5.0;                         
    riccati_params.A = A; riccati_params.B = B; riccati_params.G = G;
    riccati_params.Q = Q; riccati_params.R = R; riccati_params.gamma = gamma;
    riccati_params.P = solveRiccati(A, B, Q, R, G, gamma); 
end
function riccati_params = updateRiccatiSolution(riccati_params, nn_params)
    try
        A_updated = riccati_params.A;
        riccati_params.P = solveRiccati(A_updated, riccati_params.B, riccati_params.Q, ...
                               riccati_params.R, riccati_params.G, riccati_params.gamma);
    catch
        warning('Riccati solution failed, using previous solution');
    end
end
function u_riccati = calculateRiccatiControl(state_vector, riccati_params)
    x_riccati = state_vector(1:6); P = riccati_params.P;
    R_inv = inv(riccati_params.R); B_T = riccati_params.B';
    u_riccati_6d = -R_inv * B_T * P * x_riccati;
    u_riccati = [u_riccati_6d; zeros(3,1)]; 
end
function X = solveRiccati(A, B, Q, R, G, gamma)
    n = size(A, 1); warning('off', 'MATLAB:singularMatrix'); warning('off', 'MATLAB:nearlySingularMatrix');
    try
        X = care(A, B, Q, R);
    catch
        warning('CARE solver failed for initial P. Using 10*I as fallback.');
        X = 10 * eye(n); 
    end
    M = B * (R \ B') - (1/gamma^2) * (G * G');
    max_iter = 100; tolerance = 1e-6;
    for iter = 1:max_iter
        X_prev = X; A_cl = A - M * X_prev;
        Residual = A_cl' * X_prev + X_prev * A_cl + Q + X_prev * M * X_prev;
        try
            if max(real(eig(A_cl))) > 0.1
                X = X_prev; break;
            end
            dX = lyap(A_cl', -Residual);
            X = X_prev + dX;
        catch ME
            warning('Riccati Lyapunov step failed: %s. Returning previous solution.', ME.message);
            X = X_prev; break;
        end
        if norm(X - X_prev, 'fro') < tolerance
            break;
        end
    end
    if iter == max_iter
        warning('Riccati solver did not converge after %d iterations.', max_iter);
    end
    X = (X + X') / 2;
    warning('on', 'MATLAB:singularMatrix'); warning('on', 'MATLAB:nearlySingularMatrix');
end
function NN_params_new = trainDirectNeuralNetwork(training_data, NN_params, learning_rate, nn_config)
    % Implements Direct Learning (gradient descent on policy error)
    batch_size = 64; num_samples = length(training_data);
    if num_samples < batch_size; batch_size = num_samples; end
    indices = randperm(num_samples, batch_size);
    X_batch = [training_data(indices).state]; Y_target = [training_data(indices).target_control];
    
    % Forward Pass
    Z1 = NN_params.W1 * X_batch + NN_params.b1; A1 = tanh(Z1); 
    Z2 = NN_params.W2 * A1 + NN_params.b2; Y_pred = Z2; 
    
    % Backpropagation (MSE Loss: 0.5 * sum(error^2))
    error = Y_pred - Y_target;
    dZ2 = error; 
    
    dW2 = dZ2 * A1' / batch_size; db2 = sum(dZ2, 2) / batch_size;
    dA1 = NN_params.W2' * dZ2;
    dZ1 = dA1 .* (1 - A1.^2); % tanh derivative
    dW1 = dZ1 * X_batch' / batch_size; db1 = sum(dZ1, 2) / batch_size;
    
    % Update Weights
    NN_params_new.W2 = NN_params.W2 - learning_rate * dW2;
    NN_params_new.b2 = NN_params.b2 - learning_rate * db2;
    NN_params_new.W1 = NN_params.W1 - learning_rate * dW1;
    NN_params_new.b1 = NN_params.b1 - learning_rate * db1;
end
function output = trueNeuralNetworkForward(input, NN_params, nn_config)
    hidden_input = NN_params.W1 * input + NN_params.b1;
    hidden_output = tanh(hidden_input);
    output = NN_params.W2 * hidden_output + NN_params.b2;
end
function normalized_state = NN_Normalize_State(state)
    % Normalization scales (Error, Velocity, Integral Error, Mass Ratio, Wind)
    max_error = 10; max_velocity = 5; max_integral = 2; max_mass_ratio = 1.5; max_wind = 1.0;
    scaling_factors = [repmat(max_error, 3, 1); repmat(max_velocity, 3, 1); repmat(max_integral, 3, 1); max_mass_ratio; repmat(max_wind, 3, 1)];
    normalized_state = state ./ scaling_factors;
end
function E = Euler_Rate_Matrix(angles)
    phi = angles(1); theta = angles(2);
    E = [1, sin(phi)*tan(theta), cos(phi)*tan(theta);
         0, cos(phi), -sin(phi);
         0, sin(phi)/cos(theta), cos(phi)/cos(theta)];
end
function [position, velocity, psi_ref, name] = Generate_Trajectory(choice, duration, dt, steps)
    time = (0:steps-1) * dt;
    
    switch choice
        case 1
            waypoints = [5,  7,  10,  8,  6; -3, -6, -4,  2,  0; 2,  5,  7,  6,  4]; 
            t_wp = linspace(0,duration,size(waypoints,2));
            position = interp1(t_wp',waypoints',time','pchip')';
            velocity = [gradient(position(1,:),dt); gradient(position(2,:),dt); gradient(position(3,:),dt)];
            % Yaw calculation: Yaw follows horizontal velocity
            psi_ref = unwrap(atan2(velocity(2,:), velocity(1,:))); 
            name = 'Offset Waypoints';
            
        case 2
            waypoints = [0,  3,  3,  0,  0; 0,  0,  3,  3,  0; 0,  2,  4,  6,  8]; 
            waypoint_times = linspace(0, duration, size(waypoints,2));
            x = interp1(waypoint_times, waypoints(1,:), time, 'spline');
            y = interp1(waypoint_times, waypoints(2,:), time, 'spline');
            z = interp1(waypoint_times, waypoints(3,:), time, 'spline');
            position = [x; y; z];
            velocity = [gradient(position(1,:),dt); gradient(position(2,:),dt); gradient(position(3,:),dt)];
            % Yaw calculation: Yaw follows horizontal velocity
            psi_ref = unwrap(atan2(velocity(2,:), velocity(1,:))); 
            name = 'Square Helix Path';
            
        case 3
            waypoints = [0, 3, 1, -2, 0; 0, 2, -1, 1, 0; 0, 4, 7, 9, 12];   
            waypoint_times = linspace(0, duration, size(waypoints, 2));
            x = interp1(waypoint_times, waypoints(1,:), time, 'spline');
            y = interp1(waypoint_times, waypoints(2,:), time, 'spline');
            z = interp1(waypoint_times, waypoints(3,:), time, 'spline');
            position = [x; y; z];
            velocity = [gradient(position(1,:),dt); gradient(position(2,:),dt); gradient(position(3,:),dt)];
            % Yaw calculation: Yaw follows horizontal velocity
            psi_ref = unwrap(atan2(velocity(2,:), velocity(1,:))); 
            name = 'Custom Waypoints';
            
        otherwise
            position = zeros(3,steps); velocity = zeros(3,steps); 
            psi_ref = zeros(1, steps); 
            name = 'Stationary Hover';
    end
    
    % Ensure first yaw is zero if starting from hover
    if all(abs(velocity(1:2, 1)) < 1e-4)
        psi_ref(1) = 0;
    end
end
function payload_events = Generate_Payload_Events(duration, num_events, time)
    payload_events = struct('event_mask', false(size(time)));
    if num_events > 0
        start_time = duration * 0.1;
        end_time = duration * 0.9;
        event_times = linspace(start_time, end_time, num_events);
        for i = 1:num_events
            [~, idx] = min(abs(time - event_times(i)));
            payload_events.event_mask(idx) = true;
        end
    end
end
function Display_Results(results_table)
    
    fprintf('\n=========================================================================================================\n');
    fprintf('         HINF-NN Adaptive Quadcopter Performance: Nominal vs. Robustness\n');
    fprintf('================================B=========================================================================\n');
    
    % --- Table 1: Nominal Conditions (No Payload) ---
    fprintf('\n\n--- Table 1: Performance Under Nominal Conditions (No Payload) ---\n');
    
    nominal_data = results_table(strcmp(results_table.Payload_Condition, 'No Payload'), :);
    colNames_1 = {'Trajectory', 'Controller', '3D RMS Error (m)', 'Tracking Accuracy (%)', 'Oscillations (Error Variance)', 'Settling Time (s)', 'Control Effort (N^2*s)'};
    
    fprintf('%-20s | %-12s | %-18s | %-21s | %-31s | %-17s | %-22s\n', colNames_1{:});
    fprintf('%s\n', repmat('-', 170, 1));
    
    for i = 1:height(nominal_data)
        row = nominal_data(i, :);
        fprintf('%-20s | %-12s | %-18.4f | %-21.2f | %-31.5e | %-17.3f | %-22.3e\n', ...
                 row.Trajectory{1}, row.Controller{1}, row.RMS_Error_m, row.Accuracy_Perc, ...
                 row.Overshoot_Oscillations, row.Settling_Time_s, row.Control_Effort_N2s);
    end
    
    % --- Table 2: Robustness Analysis (4 Payload Events) ---
    fprintf('\n\n--- Table 2: Robustness Analysis (4 Payload Events) ---\n');
    
    robust_data = results_table(strcmp(results_table.Payload_Condition, '4 Payload Events'), :);
    colNames_2 = {'Trajectory', 'Controller', '3D RMS Error (m)', 'Tracking Accuracy (%)', 'Max Error at Event (m)', 'Control Effort (N^2*s)'};
    
    fprintf('%-20s | %-12s | %-18s | %-21s | %-24s | %-22s\n', colNames_2{:});
    fprintf('%s\n', repmat('-', 170, 1));
    
    for i = 1:height(robust_data)
        row = robust_data(i, :);
        max_error_at_event_m = row.Overshoot_Oscillations; 
        fprintf('%-20s | %-12s | %-18.4f | %-21.2f | %-24.4f | %-22.3e\n', ...
                 row.Trajectory{1}, row.Controller{1}, row.RMS_Error_m, row.Accuracy_Perc, ...
                 max_error_at_event_m, row.Control_Effort_N2s);
    end
    
    fprintf('\n=========================================================================================================\n');
end