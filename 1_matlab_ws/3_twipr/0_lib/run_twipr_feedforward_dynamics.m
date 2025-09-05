function [y, X, t] = run_twipr_feedforward_dynamics(u, K)
%RUN_TWIPR_FEEDFORWARD_DYNAMICS The function simulates the
%feedforward dynamics of a twipr moving along a straight line.
%   The TWIPR starts from its upright equilibrium that is stabilized by the
%   state feedback controller K. 
%   The system's input variable is a motor torque driving the wheels. 
%   The system's output variable is the chassis' pitch angle. 
%   The first input variable u of the function is a feedforward input 
%   trajectory of length N that is applied to the system
%   dynamics. 
%   The second input variable of the function K is the state feedback
%   matrix. This parameter is optional. If K is not passed to the function,
%   a default state feedback matrix is employed that stabilizes the upright
%   equilibrium.
%   The first output variable y of the function is the system's output
%   trajectory of length N that is recorded with a phase lead of m=1. 
%   The second output variable X of the function is a 4xN matrix containing
%   the state trajectory.
%   The third output variable t of the function is the time vector
%   corresponding to the sampling times of the output trajectory.
    % Trajectory Length
    N = length(u);
    % Initial state
    x = zeros(4,1);
    % Allocate output trajectory
    y = zeros(N,1);
    % Allocate state trajectory
    X = zeros(4, N);
    % State feedback design
    if(nargin < 2) % No feedback controller provided
        K = [-2.0553   -0.3862   -0.2784   -0.7079];
    end
    % Sampling period
    T = 0.02;
    % Iteratively compute the dynamics
    for n = 1:N
        % Input sample plus state feedback
        un = u(n,1) - K*x;
        % Integrate nonlinear dynamics+
        ode_function = @(x, t)dx_twipr(x, t, un);
        [~, Xode]       = ode45(ode_function, [0, T], x);
        % Extract updated state
        x = Xode(end, :)';
        % Compute the absolute angle of the second pendulum
        yn = x(1,1);
        % Save the output sample
        y(n,1)  = yn;
        % Save the state sample
        X(:, n) = x;
    end
    % Setup the time vector
    t = T*(0:N-1)';
end

