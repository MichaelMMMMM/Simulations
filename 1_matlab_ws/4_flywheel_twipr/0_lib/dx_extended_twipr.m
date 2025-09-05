function xd = dx_extended_twipr(~, x, u)
    % Extract states
    a  = x(1,1);
    ad = x(2,1);
    s  = x(3,1);
    sd = x(4,1);
    bd = x(5,1);

    % Extract inputs
    u1 = u(1,1);
    u2 = u(2,1);

    % Compute Angular accelerations
    add = (72648723*cos(a)*sin(a)*ad^2 + 51180000000*u1 + 102360000000*u2 - 37680788790*sin(a) + 7873600000*u1*cos(a))/(3*(24216241*cos(a)^2 - 597160563));
    sdd = -(7*(3445049391*sin(a)*ad^2 + 373371200000*u1 + 98420000000*u1*cos(a) + 196840000000*u2*cos(a) - 72460790010*cos(a)*sin(a)))/(3000*(24216241*cos(a)^2 - 597160563));
    bdd = -(51180000000*u1 + 699520563000*u2 - 37680788790*sin(a) + 7873600000*u1*cos(a) - 24216241000*u2*cos(a)^2 + 72648723*ad^2*cos(a)*sin(a))/(3*(24216241*cos(a)^2 - 597160563));

    % State derivative vector
    xd = [ad; add; sd; sdd; bdd];
end

