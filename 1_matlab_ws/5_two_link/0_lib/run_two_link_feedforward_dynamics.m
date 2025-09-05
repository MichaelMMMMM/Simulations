function [y, X, t] = run_two_link_feedforward_dynamics(u)
%RUN_TWO_LINK_FEEDFORWARD_DYNAMICS The function simulates the
%feedforward dynamics of a two-link robot.
%   The robot starts at angles and angular velocities of zero.
%   The system's input vector consists of two motor torques driving the two links.
%   The system's output vector are the two relative angles of the first and second link.
%   The input variable u of the function is a feedforward input trajectory of length 2N that is applied to the system
%   dynamics. The first output variable y of the function is the system's output
%   trajectory of length 2N that is recorded with a phase lead of m=1. 
%   The second output variable X of the function is a 4xN matrix containing
%   the state trajectory.
%   The third output variable t of the function is the time vector
%   corresponding to the sampling times of the output trajectory.
    % Trajectory Length
    N = length(u)/2;
    % Initial state
    x = zeros(4,1);
    % Allocate output trajectory
    y = zeros(2*N,1);
    % Allocate state trajectory
    X = zeros(4, N);
    % Sampling period
    T = 0.02;
    % Iteratively compute the dynamics
    for n = 1:N
        % Input sample
        un = u(1+2*(n-1):2*n,1);
        % Integrate nonlinear dynamics
        ode_function = @(x, t)dx_two_link(x, t, un);
        [~, Xode]       = ode45(ode_function, [0, T], x);
        % Extract updated state
        x = Xode(end, :)';
        % Fetch the output samples which are the angles of the first and
        % second
        yn = x([1;3],1);
        % Save the output sample
        y(1+2*(n-1):2*n,1)  = yn;
        % Save the state sample
        X(:, n) = x;
    end
    % Setup the time vector
    t = T*(0:N-1)';
end

