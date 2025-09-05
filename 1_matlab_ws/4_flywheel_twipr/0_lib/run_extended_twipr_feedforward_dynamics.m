function [y, X, t] = run_extended_twipr_feedforward_dynamics(u, K)
%RUN_EXTENDED_TWIPR_FEEDFORWARD_DYNAMICS The function simulates the
% feedforward dynamics of a extended twipr that is actuated by an additional
% motor that drives a flyhweel. The robot moves along a straight line.
%   The E-TWIPR starts from its upright equilibrium that is stabilized by the
%   state feedback controller K. 
%   The system's input variables is a motor torque driving the wheels and a
%   motor torque driving the flywheel. 
%   The system's output variables are the chassis' pitch angle and the 
%   position of the wheels. 
%   The first input variable u of the function is a feedforward input 
%   trajectory of length 2N that is applied to the system
%   dynamics. 
%   The second input variable of the function K is the state feedback
%   matrix. This parameter is optional. If K is not passed to the function,
%   a default state feedback matrix is employed that stabilizes the upright
%   equilibrium.
%   The first output variable y of the function is the system's output
%   trajectory of length 2N that is recorded with a phase lead of m=1. 
%   The second output variable X of the function is a 5xN matrix containing
%   the state trajectory.
%   The third output variable t of the function is the time vector
%   corresponding to the sampling times of the output trajectory.
    % Trajectory Length
    N = length(u)/2;
    % Initial state
    x = zeros(5,1);
    % Allocate output trajectory
    y = zeros(N,1);
    % Allocate state trajectory
    X = zeros(5, N);
    % State feedback design
    if(nargin < 2) % No feedback controller provided
        load('1_data\linear_discrete_time_model_extended_twipr.mat');
        Q = diag([1, 0.1, 1, 0.1, 0.001]);
        R = diag([10, 50]);
        K = dlqr(A, B, Q, R);
    end
    % Sampling period
    T = 0.02;
    % Iteratively compute the dynamics
    for n = 1:N
        % Input sample plus state feedback
        un = u(1+2*(n-1):2*n,1) - K*x;
        % Integrate nonlinear dynamics
        ode_function = @(x, t)dx_extended_twipr(x, t, un);
        [~, Xode]       = ode45(ode_function, [0, T], x);
        % Extract updated state
        x = Xode(end, :)';
        % Extract the output vector
        yn = x([1;3],1);
        % Save the output sample
        y(1+2*(n-1):2*n,1)  = yn;
        % Save the state sample
        X(:, n) = x;
    end
    % Setup the time vector
    t = T*(0:N-1)';
end

