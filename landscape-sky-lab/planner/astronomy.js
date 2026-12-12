/* Landscape & Night-Sky Lab — Plain-JS Offline Astronomy Engine
 * References:
 *   1. Jean Meeus, "Astronomical Algorithms", 2nd ed. (Ch. 7 JD, Ch. 12 Sidereal, Ch. 21 Precession,
 *      Ch. 22 Nutation, Ch. 25 Solar Coord, Ch. 40 Topocentric Parallax, Ch. 47 Lunar ELP2000-82 truncated)
 *   2. G. G. Bennett (1982), "The Calculation of Astronomical Refraction in Marine Navigation",
 *      Journal of Navigation 35(2), scaled by ISA barometric pressure P(h) & observer temperature T
 *   3. Geometric horizon dip: arccos(R_earth / (R_earth + h_rel))
 *   4. Galactic Center (Sgr A*, J2000): RA 17h45m40.04s, Dec -29d00m28.1s (Reid & Brunthaler 2004)
 *   5. Polaris (Alpha UMi, J2000 + proper motion): RA 02h31m49.09s, Dec +89d15m50.8s (Hipparcos)
 */
(function (root) {
  "use strict";

  const DEG = Math.PI / 180;
  const RAD = 180 / Math.PI;
  const EARTH_RADIUS_KM = 6378.137;
  const EARTH_FLAT = 1 / 298.257223563;

  function mod360(x) {
    let r = x % 360;
    return r < 0 ? r + 360 : r;
  }

  function sind(d) { return Math.sin(d * DEG); }
  function cosd(d) { return Math.cos(d * DEG); }
  function tand(d) { return Math.tan(d * DEG); }

  function deltaTSeconds(year) {
    // Polynomial fit for 2005-2050 (Espenak & Meeus, Five Millennium Canon)
    const t = year - 2000;
    return 62.92 + 0.32217 * t + 0.005589 * t * t;
  }

  function dateToJD(date) {
    return date.getTime() / 86400000 + 2440587.5;
  }

  function jdToDate(jd) {
    return new Date((jd - 2440587.5) * 86400000);
  }

  function pressureHpaFromAlt(altMeters) {
    const h = Math.max(-500, Math.min(11000, altMeters || 0));
    return 1013.25 * Math.pow(1 - 2.25577e-5 * h, 5.25588);
  }

  function horizonDipDeg(relHeightMeters) {
    const h = Math.max(0, relHeightMeters || 0);
    if (h <= 0) return 0;
    const R_m = EARTH_RADIUS_KM * 1000;
    return Math.acos(R_m / (R_m + h)) * RAD;
  }

  function bennettRefractionDeg(trueAltDeg, pressureHpa, tempC) {
    // Bennett (1982) inverted smoothly from true geometric altitude to apparent refraction
    if (trueAltDeg < -3.0) return 0;
    const P = pressureHpa == null ? 1013.25 : Math.max(0, pressureHpa);
    if (P === 0) return 0;
    const T = tempC == null ? 10 : tempC;
    const scale = (P / 1010.0) * (283.15 / (273.15 + T));
    let app = trueAltDeg;
    for (let i = 0; i < 3; i++) {
      const h = Math.max(-1.0, app);
      const R_arcmin = 1.0 / Math.tan((h + 7.31 / (h + 4.4)) * DEG);
      const R_deg = (R_arcmin / 60.0) * scale;
      app = trueAltDeg + R_deg;
    }
    return app - trueAltDeg;
  }

  function nutationAndObliquity(T) {
    const D = mod360(297.85036 + 445267.111480 * T - 0.0019142 * T * T + T * T * T / 189474);
    const M = mod360(357.52772 + 35999.050340 * T - 0.0001603 * T * T - T * T * T / 300000);
    const Mp = mod360(134.96298 + 477198.867398 * T + 0.0086972 * T * T + T * T * T / 56250);
    const F = mod360(93.27191 + 483202.017538 * T - 0.0036825 * T * T + T * T * T / 327270);
    const Om = mod360(125.04452 - 1934.136261 * T + 0.0020708 * T * T + T * T * T / 450000);
    const Lp = mod360(218.3165 + 481267.8813 * T);
    const L = mod360(280.4665 + 36000.7698 * T);

    // Meeus Ch. 22 nutation in longitude (arcsec) and obliquity (arcsec)
    const dPsiArcsec = -17.20 * sind(Om) - 1.32 * sind(2 * L) - 0.23 * sind(2 * Lp) + 0.21 * sind(2 * Om);
    const dEpsArcsec = 9.20 * cosd(Om) + 0.57 * cosd(2 * L) + 0.10 * cosd(2 * Lp) - 0.09 * cosd(2 * Om);
    const eps0 = 23.43929111 - (46.8150 * T + 0.00059 * T * T - 0.001813 * T * T * T) / 3600.0;
    const eps = eps0 + dEpsArcsec / 3600.0;
    return {
      dPsiDeg: dPsiArcsec / 3600.0,
      dEpsDeg: dEpsArcsec / 3600.0,
      eps0: eps0,
      eps: eps,
      D: D, M: M, Mp: Mp, F: F, Om: Om, Lp: Lp
    };
  }

  function greenwichApparentSiderealDeg(jdUT, T_TT) {
    const T_ut = (jdUT - 2451545.0) / 36525.0;
    const gmst = mod360(
      280.46061837 +
      360.98564736629 * (jdUT - 2451545.0) +
      0.000387933 * T_ut * T_ut -
      (T_ut * T_ut * T_ut) / 38710000.0
    );
    const nut = nutationAndObliquity(T_TT);
    return mod360(gmst + nut.dPsiDeg * cosd(nut.eps));
  }

  function sunEquatorial(T, nut) {
    const L0 = mod360(280.46646 + 36000.76983 * T + 0.0003032 * T * T);
    const M = mod360(357.52911 + 35999.05029 * T - 0.0001537 * T * T);
    const e = 0.016708634 - 0.000042037 * T - 0.0000001267 * T * T;
    const C =
      (1.914602 - 0.004817 * T - 0.000014 * T * T) * sind(M) +
      (0.019993 - 0.000101 * T) * sind(2 * M) +
      0.000289 * sind(3 * M);
    const trueLon = L0 + C;
    const trueAnom = M + C;
    const R_AU = (1.000001018 * (1 - e * e)) / (1 + e * cosd(trueAnom));
    const appLon = trueLon - 0.00569 - 0.00478 * sind(nut.Om);

    const ra = mod360(Math.atan2(cosd(nut.eps) * sind(appLon), cosd(appLon)) * RAD);
    const dec = Math.asin(Math.max(-1, Math.min(1, sind(nut.eps) * sind(appLon)))) * RAD;
    return { raDeg: ra, decDeg: dec, distAU: R_AU, distKm: R_AU * 149597870.7, appLonDeg: appLon };
  }

  // Meeus Ch. 47 Tables 47.A and 47.B (60 main periodic terms for Moon longitude, distance, latitude)
  const MOON_LR = [
    [0,0,1,0,6288774,-20905355],[2,0,-1,0,1274027,-3699111],[2,0,0,0,658314,-2955968],[0,0,2,0,213618,-569925],
    [0,1,0,0,-185116,48888],[0,0,0,2,-114332,-3149],[2,0,-2,0,58793,246158],[2,-1,-1,0,57066,-152138],
    [2,0,1,0,53322,-170733],[2,-1,0,0,45758,-204586],[0,1,-1,0,-40923,-129620],[1,0,0,0,-34720,108743],
    [0,1,1,0,-30383,104755],[2,0,0,-2,15327,10321],[0,0,1,2,-12528,0],[0,0,1,-2,10980,79661],
    [4,0,-1,0,10675,-34782],[0,0,3,0,10034,-23210],[4,0,-2,0,8548,-21636],[2,1,-1,0,-7888,24208],
    [2,1,0,0,-6766,30824],[1,0,-1,0,-5163,-8379],[1,1,0,0,4987,-16675],[2,-1,1,0,4036,-12831],
    [2,0,2,0,3994,-10445],[4,0,0,0,3861,-11650],[2,0,-3,0,3665,14403],[0,1,-2,0,-2689,-7003],
    [2,0,-1,2,-2602,0],[2,-1,-2,0,2390,10056],[1,0,1,0,-2348,6322],[2,-2,0,0,2236,-9884],
    [0,1,2,0,-2120,5751],[0,2,0,0,-2069,0],[2,-2,-1,0,2048,-4950],[2,0,1,-2,-1773,4130],
    [2,0,0,2,-1595,0],[4,-1,-1,0,1215,-3958],[0,0,2,2,-1110,0],[3,0,-1,0,-892,3258],
    [2,1,1,0,-810,2616],[4,-1,-2,0,759,-1897],[0,2,-1,0,-713,-2117],[2,2,-1,0,-700,2354],
    [2,1,-2,0,691,0],[2,-1,0,-2,596,0],[4,0,1,0,549,-1423],[0,0,4,0,537,-1117],
    [4,-1,0,0,520,-1571],[1,0,-2,0,-487,-1739],[2,1,0,-2,-399,0],[0,0,2,-2,-381,-4421],
    [1,1,1,0,351,0],[3,0,-2,0,-340,0],[4,0,-3,0,330,0],[2,-1,2,0,327,0],
    [0,2,1,0,-323,1165],[1,1,-1,0,299,0],[2,0,3,0,294,0],[2,0,-1,-2,0,8752]
  ];
  const MOON_B = [
    [0,0,0,1,5128122],[0,0,1,1,280602],[0,0,1,-1,277693],[2,0,0,-1,173237],[2,0,-1,1,55413],
    [2,0,-1,-1,46271],[2,0,0,1,32573],[0,0,2,1,17198],[2,0,1,-1,9266],[0,0,2,-1,8822],
    [2,-1,0,-1,8216],[2,0,-2,-1,4324],[2,0,1,1,4200],[2,1,0,-1,-3359],[2,-1,-1,1,2463],
    [2,-1,0,1,2211],[2,-1,-1,-1,2065],[0,1,-1,-1,-1870],[4,0,-1,-1,1828],[0,1,0,1,-1794],
    [0,0,0,3,-1749],[0,1,-1,1,-1565],[1,0,0,1,-1491],[0,1,1,1,-1475],[0,1,1,-1,-1410],
    [0,1,0,-1,-1344],[1,0,0,-1,-1335],[0,0,3,1,1107],[4,0,0,-1,1021],[4,0,-1,1,833],
    [0,0,1,-3,777],[4,0,-2,1,671],[2,0,0,-3,607],[2,0,2,-1,596],[2,-1,1,-1,491],
    [2,0,-2,1,-451],[0,0,3,-1,439],[2,0,2,1,422],[2,0,-3,-1,421],[2,1,-1,1,-366],
    [2,1,0,1,-351],[4,0,0,1,331],[2,-1,1,1,315],[2,-2,0,-1,302],[0,0,1,3,-283],
    [2,1,1,-1,-229],[1,1,0,-1,223],[1,1,0,1,223],[0,1,-2,-1,-220],[2,1,-1,-1,-220],
    [1,0,1,1,-185],[2,-1,-2,-1,181],[0,1,2,1,-177],[4,0,-2,-1,176],[4,-1,-1,-1,166],
    [1,0,1,-1,-164],[4,0,1,-1,132],[1,0,-1,-1,-119],[4,-1,0,-1,115],[2,-2,0,1,107]
  ];

  function moonEquatorial(T, nut) {
    const Lp = mod360(218.3164477 + 481267.88123421 * T - 0.0015786 * T * T + T * T * T / 538841 - T * T * T * T / 65194000);
    const D = mod360(297.8501921 + 445267.1114034 * T - 0.0018819 * T * T + T * T * T / 545868 - T * T * T * T / 113065000);
    const M = mod360(357.5291092 + 35999.0502909 * T - 0.0001536 * T * T + T * T * T / 24490000);
    const Mp = mod360(134.9633964 + 477198.8675055 * T + 0.0087414 * T * T + T * T * T / 69699 - T * T * T * T / 14712000);
    const F = mod360(93.2720950 + 483202.0175233 * T - 0.0036539 * T * T - T * T * T / 3526000 + T * T * T * T / 863310000);
    const A1 = mod360(119.75 + 131.849 * T);
    const A2 = mod360(53.09 + 479264.290 * T);
    const A3 = mod360(313.45 + 481266.484 * T);
    const E = 1 - 0.002516 * T - 0.0000074 * T * T;
    const E2 = E * E;

    let sumL = 0, sumR = 0, sumB = 0;
    for (let i = 0; i < MOON_LR.length; i++) {
      const row = MOON_LR[i];
      const arg = row[0] * D + row[1] * M + row[2] * Mp + row[3] * F;
      const absM = Math.abs(row[1]);
      const eFac = absM === 1 ? E : absM === 2 ? E2 : 1;
      if (row[4] !== 0) sumL += row[4] * eFac * sind(arg);
      if (row[5] !== 0) sumR += row[5] * eFac * cosd(arg);
    }
    sumL += 3958 * sind(A1) + 1962 * sind(Lp - F) + 318 * sind(A2);

    for (let i = 0; i < MOON_B.length; i++) {
      const row = MOON_B[i];
      const arg = row[0] * D + row[1] * M + row[2] * Mp + row[3] * F;
      const absM = Math.abs(row[1]);
      const eFac = absM === 1 ? E : absM === 2 ? E2 : 1;
      sumB += row[4] * eFac * sind(arg);
    }
    sumB += -2235 * sind(Lp) + 382 * sind(A3) + 175 * sind(A1 - F) + 175 * sind(A1 + F) + 127 * sind(Lp - Mp) - 115 * sind(Lp + Mp);

    const lambda = Lp + sumL / 1e6 + nut.dPsiDeg;
    const beta = sumB / 1e6;
    const distKm = 385000.56 + sumR / 1000.0;

    const sinL = sind(lambda), cosL = cosd(lambda);
    const sinB = sind(beta), cosB = cosd(beta);
    const sinE = sind(nut.eps), cosE = cosd(nut.eps);

    const ra = mod360(Math.atan2(sinL * cosE - (sinB / cosB) * sinE, cosL) * RAD);
    const dec = Math.asin(Math.max(-1, Math.min(1, sinB * cosE + cosB * sinE * sinL))) * RAD;
    return { raDeg: ra, decDeg: dec, distKm: distKm };
  }

  function geocentricToTopocentric(raDeg, decDeg, distKm, latDeg, lonDeg, elevM, gastDeg) {
    // Meeus Ch. 40 topocentric parallax correction on WGS84 oblate Earth
    const b_a = 1.0 - EARTH_FLAT;
    const u = Math.atan(b_a * Math.tan(latDeg * DEG));
    const h_km = (elevM || 0) / 1000.0;
    const rhoSinPhi = b_a * Math.sin(u) + (h_km / EARTH_RADIUS_KM) * sind(latDeg);
    const rhoCosPhi = Math.cos(u) + (h_km / EARTH_RADIUS_KM) * cosd(latDeg);

    const sinPi = EARTH_RADIUS_KM / distKm;
    const lst = mod360(gastDeg + lonDeg);
    const H = mod360(lst - raDeg);

    const cosD = cosd(decDeg), sinD = sind(decDeg);
    const sinH = sind(H), cosH = cosd(H);

    const dAlpha = Math.atan2(-rhoCosPhi * sinPi * sinH, cosD - rhoCosPhi * sinPi * cosH) * RAD;
    const raTopo = mod360(raDeg + dAlpha);
    const decTopo = Math.atan2(
      (sinD - rhoSinPhi * sinPi) * cosd(dAlpha),
      cosD - rhoCosPhi * sinPi * cosH
    ) * RAD;
    return { raDeg: raTopo, decDeg: decTopo, lstDeg: lst };
  }

  function equatorialToHorizontal(raDeg, decDeg, latDeg, lonDeg, gastDeg, pressureHpa, tempC) {
    const lst = mod360(gastDeg + lonDeg);
    const H = lst - raDeg;
    const sinLat = sind(latDeg), cosLat = cosd(latDeg);
    const sinDec = sind(decDeg), cosDec = cosd(decDeg);
    const cosH = cosd(H), sinH = sind(H);

    const sinAlt = sinLat * sinDec + cosLat * cosDec * cosH;
    const geomAlt = Math.asin(Math.max(-1, Math.min(1, sinAlt))) * RAD;
    // Azimuth measured clockwise from North (0=N, 90=E, 180=S, 270=W)
    const y = -sinH * cosDec;
    const x = cosLat * sinDec - sinLat * cosDec * cosH;
    const az = mod360(Math.atan2(y, x) * RAD);

    const refr = bennettRefractionDeg(geomAlt, pressureHpa, tempC);
    return {
      azimuthDeg: az,
      altitudeGeomDeg: geomAlt,
      altitudeAppDeg: geomAlt + refr,
      refractionDeg: refr,
      hourAngleDeg: mod360(H)
    };
  }

  function precessJ2000ToDate(raJ2000Deg, decJ2000Deg, T, nut, pmRaMasYr, pmDecMasYr) {
    // Proper motion from J2000
    const years = T * 100.0;
    const ra0 = raJ2000Deg + ((pmRaMasYr || 0) * years) / 3600000.0 / Math.max(0.01, cosd(decJ2000Deg));
    const dec0 = Math.max(-89.9999, Math.min(89.9999, decJ2000Deg + ((pmDecMasYr || 0) * years) / 3600000.0));

    // Rigorous equatorial precession from J2000 (Meeus Eq. 21.3)
    const zeta = (2306.2181 * T + 0.30188 * T * T + 0.017998 * T * T * T) / 3600.0;
    const z = (2306.2181 * T + 1.09468 * T * T + 0.018203 * T * T * T) / 3600.0;
    const theta = (2004.3109 * T - 0.42665 * T * T - 0.041833 * T * T * T) / 3600.0;

    const A = cosd(dec0) * sind(ra0 + zeta);
    const B = cosd(theta) * cosd(dec0) * cosd(ra0 + zeta) - sind(theta) * sind(dec0);
    const C = sind(theta) * cosd(dec0) * cosd(ra0 + zeta) + cosd(theta) * sind(dec0);

    const raMean = mod360(Math.atan2(A, B) * RAD + z);
    const decMean = Math.asin(Math.max(-1, Math.min(1, C))) * RAD;

    // Apply nutation in RA/Dec (Meeus Eq. 23.1)
    const sinE = sind(nut.eps0), cosE = cosd(nut.eps0);
    const dRA = (cosE + sinE * sind(raMean) * tand(decMean)) * nut.dPsiDeg - (cosd(raMean) * tand(decMean)) * nut.dEpsDeg;
    const dDec = (sinE * cosd(raMean)) * nut.dPsiDeg + sind(raMean) * nut.dEpsDeg;

    return { raDeg: mod360(raMean + dRA), decDeg: Math.max(-90, Math.min(90, decMean + dDec)) };
  }

  function angularSeparationDeg(ra1, dec1, ra2, dec2) {
    const cosSep = sind(dec1) * sind(dec2) + cosd(dec1) * cosd(dec2) * cosd(ra1 - ra2);
    return Math.acos(Math.max(-1, Math.min(1, cosSep))) * RAD;
  }

  function moonIllumination(sunEq, moonEq) {
    const phi = angularSeparationDeg(sunEq.raDeg, sunEq.decDeg, moonEq.raDeg, moonEq.decDeg);
    const inc = Math.atan2(sunEq.distKm * sind(phi), moonEq.distKm - sunEq.distKm * cosd(phi)) * RAD;
    const k = (1 + cosd(inc)) / 2;
    // Waxing when ecliptic longitude difference sin(lambda_moon - lambda_sun) > 0
    const dRA = mod360(moonEq.raDeg - sunEq.raDeg);
    const waxing = dRA < 180;
    return { fraction: k, pct: k * 100, phaseAngleDeg: inc, elongationDeg: phi, waxing: waxing };
  }

  // Sgr A* (Galactic Center) J2000 & Polaris J2000
  const SGR_A_J2000 = { ra: 266.41683, dec: -29.00781 };
  const POLARIS_J2000 = { ra: 37.95456, dec: 89.26411, pmRa: 198.77, pmDec: -15.20 };
  const SIGMA_OCT_J2000 = { ra: 317.195, dec: -88.956 };

  function computeSkyState(date, observer) {
    const lat = Number(observer.lat);
    const lon = Number(observer.lon);
    const elevM = Number(observer.elevationM || 0);
    const relDipM = observer.relHorizonM == null ? elevM : Number(observer.relHorizonM);
    const tempC = observer.tempC == null ? 5 : Number(observer.tempC);
    const pressureHpa = observer.pressureHpa == null ? pressureHpaFromAlt(elevM) : Number(observer.pressureHpa);

    const jd = dateToJD(date);
    const year = date.getUTCFullYear() + (date.getUTCMonth() + 0.5) / 12;
    const jdTT = jd + deltaTSeconds(year) / 86400.0;
    const T = (jdTT - 2451545.0) / 36525.0;

    const nut = nutationAndObliquity(T);
    const gast = greenwichApparentSiderealDeg(jd, T);
    const dip = horizonDipDeg(relDipM);

    const sunGeo = sunEquatorial(T, nut);
    const sunTopo = geocentricToTopocentric(sunGeo.raDeg, sunGeo.decDeg, sunGeo.distKm, lat, lon, elevM, gast);
    const sunHoriz = equatorialToHorizontal(sunTopo.raDeg, sunTopo.decDeg, lat, lon, gast, pressureHpa, tempC);

    const moonGeo = moonEquatorial(T, nut);
    const moonTopo = geocentricToTopocentric(moonGeo.raDeg, moonGeo.decDeg, moonGeo.distKm, lat, lon, elevM, gast);
    const moonHoriz = equatorialToHorizontal(moonTopo.raDeg, moonTopo.decDeg, lat, lon, gast, pressureHpa, tempC);
    const moonIllum = moonIllumination(sunGeo, moonGeo);

    const gcEq = precessJ2000ToDate(SGR_A_J2000.ra, SGR_A_J2000.dec, T, nut, 0, 0);
    const gcHoriz = equatorialToHorizontal(gcEq.raDeg, gcEq.decDeg, lat, lon, gast, pressureHpa, tempC);

    const poleStar = lat >= 0 ? POLARIS_J2000 : SIGMA_OCT_J2000;
    const polEq = precessJ2000ToDate(poleStar.ra, poleStar.dec, T, nut, poleStar.pmRa || 0, poleStar.pmDec || 0);
    const polHoriz = equatorialToHorizontal(polEq.raDeg, polEq.decDeg, lat, lon, gast, pressureHpa, tempC);

    // Polaris clock position (viewed through polar scope: 12 o'clock = HA=0 upper culmination)
    const polarisClockHour = mod360(180 - polHoriz.hourAngleDeg) / 30.0;
    const moonGcSepDeg = angularSeparationDeg(moonTopo.raDeg, moonTopo.decDeg, gcEq.raDeg, gcEq.decDeg);

    return {
      isoUtc: date.toISOString(),
      jd: jd,
      pressureHpa: pressureHpa,
      horizonDipDeg: dip,
      sun: {
        azimuthDeg: sunHoriz.azimuthDeg,
        altitudeGeomDeg: sunHoriz.altitudeGeomDeg,
        altitudeAppDeg: sunHoriz.altitudeAppDeg,
        altitudeAboveDipDeg: sunHoriz.altitudeAppDeg + dip,
        refractionDeg: sunHoriz.refractionDeg,
        raDeg: sunTopo.raDeg,
        decDeg: sunTopo.decDeg
      },
      moon: {
        azimuthDeg: moonHoriz.azimuthDeg,
        altitudeGeomDeg: moonHoriz.altitudeGeomDeg,
        altitudeAppDeg: moonHoriz.altitudeAppDeg,
        altitudeAboveDipDeg: moonHoriz.altitudeAppDeg + dip,
        refractionDeg: moonHoriz.refractionDeg,
        illuminationPct: moonIllum.pct,
        phaseFraction: moonIllum.fraction,
        waxing: moonIllum.waxing,
        elongationDeg: moonIllum.elongationDeg,
        distKm: moonGeo.distKm,
        raDeg: moonTopo.raDeg,
        decDeg: moonTopo.decDeg
      },
      galacticCore: {
        azimuthDeg: gcHoriz.azimuthDeg,
        altitudeGeomDeg: gcHoriz.altitudeGeomDeg,
        altitudeAppDeg: gcHoriz.altitudeAppDeg,
        moonSeparationDeg: moonGcSepDeg
      },
      polaris: {
        name: lat >= 0 ? "Polaris (Alpha UMi)" : "Sigma Octantis (South Pole)",
        azimuthDeg: polHoriz.azimuthDeg,
        altitudeGeomDeg: polHoriz.altitudeGeomDeg,
        altitudeAppDeg: polHoriz.altitudeAppDeg,
        clockHour: polarisClockHour
      }
    };
  }

  function findThresholdCrossings(samples, getter, threshold) {
    const events = [];
    for (let i = 1; i < samples.length; i++) {
      const a = samples[i - 1], b = samples[i];
      const va = getter(a.state) - threshold;
      const vb = getter(b.state) - threshold;
      if ((va < 0 && vb >= 0) || (va >= 0 && vb < 0)) {
        const direction = vb >= va ? "rise" : "set";
        let tLo = a.ms, tHi = b.ms, vLo = va;
        for (let iter = 0; iter < 16; iter++) {
          const mid = 0.5 * (tLo + tHi);
          const vm = getter(a.evalAt(mid)) - threshold;
          if ((vLo <= 0 && vm <= 0) || (vLo >= 0 && vm >= 0)) {
            tLo = mid; vLo = vm;
          } else {
            tHi = mid;
          }
        }
        const tCross = 0.5 * (tLo + tHi);
        events.push({ timeMs: tCross, isoUtc: new Date(tCross).toISOString(), direction: direction, state: a.evalAt(tCross) });
      }
    }
    return events;
  }

  function computeDaySummary(localDateStr, tzOffsetHours, observer, terrainMaskFn) {
    // Build 24h local day window from localDateStr (YYYY-MM-DD) & explicit tzOffsetHours
    const parts = localDateStr.split("-").map(Number);
    const localMidnightUtcMs = Date.UTC(parts[0], parts[1] - 1, parts[2], 0, 0, 0) - tzOffsetHours * 3600000;
    const stepMin = 10;
    const steps = (24 * 60) / stepMin;
    const samples = [];

    const evalAt = (ms) => computeSkyState(new Date(ms), observer);
    for (let i = 0; i <= steps; i++) {
      const ms = localMidnightUtcMs + i * stepMin * 60000;
      samples.push({ ms: ms, state: evalAt(ms), evalAt: evalAt });
    }

    const dip = samples[0].state.horizonDipDeg;
    const sunUpperLimbOffset = -0.2666; // solar semi-diameter (~16 arcmin); refraction already inside altitudeAppDeg
    const terrainAlt = (az) => (typeof terrainMaskFn === "function" ? terrainMaskFn(az) : -dip);

    const sunEffective = (st) => st.sun.altitudeAppDeg - terrainAlt(st.sun.azimuthDeg);
    const sunFlatHorizon = (st) => st.sun.altitudeAppDeg + dip - sunUpperLimbOffset;

    const sunEvents = findThresholdCrossings(samples, sunFlatHorizon, 0);
    const terrainSunEvents = typeof terrainMaskFn === "function" ? findThresholdCrossings(samples, (st) => st.sun.altitudeAppDeg - sunUpperLimbOffset - terrainAlt(st.sun.azimuthDeg), 0) : sunEvents;
    const civilEvents = findThresholdCrossings(samples, (st) => st.sun.altitudeGeomDeg, -6);
    const nautEvents = findThresholdCrossings(samples, (st) => st.sun.altitudeGeomDeg, -12);
    const astroEvents = findThresholdCrossings(samples, (st) => st.sun.altitudeGeomDeg, -18);
    const goldenTop = findThresholdCrossings(samples, (st) => st.sun.altitudeGeomDeg, 6);
    const goldenBot = findThresholdCrossings(samples, (st) => st.sun.altitudeGeomDeg, -4);
    const moonEvents = findThresholdCrossings(samples, (st) => st.moon.altitudeAppDeg + dip - 0.258 - (typeof terrainMaskFn === "function" ? Math.max(-dip, terrainAlt(st.moon.azimuthDeg)) - (-dip) : 0), 0);

    const minSun = Math.min(...samples.map((s) => s.state.sun.altitudeGeomDeg));
    const maxSun = Math.max(...samples.map((s) => s.state.sun.altitudeGeomDeg));
    let polarStatus = "normal";
    if (minSun > -0.266) polarStatus = "polar_day";
    else if (maxSun < -0.266) polarStatus = "polar_night";

    // Milky Way Core visibility window over the 24h window (astro night or partial twilight, GC >= max(8, terrain))
    let mwMinutes = 0;
    let mwDarkMinutes = 0;
    let mwStartMs = null, mwEndMs = null;
    let mwBestState = null;
    let mwBestScore = -1e9;
    for (let i = 0; i < samples.length - 1; i++) {
      const st = samples[i].state;
      const tMask = typeof terrainMaskFn === "function" ? terrainAlt(st.galacticCore.azimuthDeg) : 0;
      const gcAbove = st.galacticCore.altitudeAppDeg > Math.max(8, tMask + 2);
      const skyDark = st.sun.altitudeGeomDeg <= -12;
      const fullAstroDark = st.sun.altitudeGeomDeg <= -18;
      if (gcAbove && skyDark) {
        mwMinutes += stepMin;
        if (mwStartMs === null) mwStartMs = samples[i].ms;
        mwEndMs = samples[i + 1].ms;
        const moonUp = st.moon.altitudeAppDeg > -1;
        const moonPenalty = moonUp ? (st.moon.illuminationPct / 100) * Math.max(0.2, 1.0 - st.galacticCore.moonSeparationDeg / 140) * 40 : 0;
        const score = st.galacticCore.altitudeAppDeg + (fullAstroDark ? 25 : 0) - moonPenalty;
        if (fullAstroDark) mwDarkMinutes += stepMin;
        if (score > mwBestScore) {
          mwBestScore = score;
          mwBestState = st;
        }
      }
    }

    const noonState = samples[Math.floor(samples.length / 2)].state;
    const midnightState = samples[0].state;

    return {
      date: localDateStr,
      tzOffsetHours: tzOffsetHours,
      polarStatus: polarStatus,
      horizonDipDeg: dip,
      pressureHpa: noonState.pressureHpa,
      sunEvents: sunEvents,
      terrainSunEvents: terrainSunEvents,
      civilTwilight: civilEvents,
      nauticalTwilight: nautEvents,
      astronomicalTwilight: astroEvents,
      goldenHourBounds: { top6deg: goldenTop, bottomNeg4deg: goldenBot },
      moonEvents: moonEvents,
      moonNoon: noonState.moon,
      moonMidnight: midnightState.moon,
      polaris: midnightState.polaris,
      milkyWay: {
        visibleMinutes: mwMinutes,
        fullDarkMinutes: mwDarkMinutes,
        windowStartIso: mwStartMs ? new Date(mwStartMs).toISOString() : null,
        windowEndIso: mwEndMs ? new Date(mwEndMs).toISOString() : null,
        peakCoreAltDeg: mwBestState ? mwBestState.galacticCore.altitudeAppDeg : null,
        peakCoreAzDeg: mwBestState ? mwBestState.galacticCore.azimuthDeg : null,
        moonSepAtPeakDeg: mwBestState ? mwBestState.galacticCore.moonSeparationDeg : null,
        moonIllumAtPeakPct: mwBestState ? mwBestState.moon.illuminationPct : null
      },
      samples: samples.map((s) => ({
        ms: s.ms,
        sunAlt: s.state.sun.altitudeAppDeg,
        sunAz: s.state.sun.azimuthDeg,
        moonAlt: s.state.moon.altitudeAppDeg,
        moonAz: s.state.moon.azimuthDeg,
        gcAlt: s.state.galacticCore.altitudeAppDeg,
        gcAz: s.state.galacticCore.azimuthDeg
      }))
    };
  }

  function starTrailRules(focalMm, pixelPitchUm, decDeg) {
    // 500 rule vs NPF rule (Frédéric Michaud / SAHavre): t = (35*N + 30*p) / (f * cos(dec)) simplified for sharp stars (k=1..2)
    // Uses user-editable pixel pitch (um) instead of guessing camera specs!
    const f = Math.max(8, focalMm || 24);
    const cosD = Math.max(0.15, cosd(decDeg || 0));
    const rule500 = 500.0 / f;
    const rule300 = 300.0 / f;
    const p = Math.max(1.0, pixelPitchUm || 4.0);
    // NPF at f/2.8 default aperture (k=1 pinpoint, k=2 slight trail acceptable)
    const npfF28 = (16.9 * 2.8 + 0.1 * f + 13.7 * p) / (f * cosD);
    // Angular star drift rate: 15.041 deg/hour * cos(dec) = 0.004178 * cos(dec) deg/s
    const degPerSec = (360.0 / 86164.09) * cosD;
    return {
      rule500Sec: Number(rule500.toFixed(1)),
      rule300Sec: Number(rule300.toFixed(1)),
      npfF28Sec: Number(npfF28.toFixed(1)),
      driftArcsecPerSec: Number((degPerSec * 3600).toFixed(2))
    };
  }

  const API = {
    computeSkyState,
    computeDaySummary,
    pressureHpaFromAlt,
    horizonDipDeg,
    bennettRefractionDeg,
    starTrailRules,
    dateToJD,
    jdToDate
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = API;
  }
  root.LSL_ASTRO = API;
})(typeof globalThis !== "undefined" ? globalThis : this);
