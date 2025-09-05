function xd = dx_twipr(~, x, u)
    % Extract states
    a  = x(1,1);
    ad = x(2,1);
    s  = x(3,1);
    sd = x(4,1);

    % Compute Angular accelerations
    add = (72648723*cos(a)*sin(a)*ad^2 + 51180000000*u - 52943893110*sin(a) + 7873600000*u*cos(a))/(3*(24216241*cos(a)^2 - 597160563));
    sdd = -(7*(3445049391*sin(a)*ad^2 + 373371200000*u + 98420000000*u*cos(a) - 101811996090*cos(a)*sin(a)))/(3000*(24216241*cos(a)^2 - 597160563));

    % State derivative vector
    xd = [ad; add; sd; sdd];
end

