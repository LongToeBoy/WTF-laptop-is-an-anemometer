# Roadmap

Ordered by what most reduces scientific uncertainty.

1. **First hardware session.** Run pre-flight, characterisation, baseline and drift
   (VALIDATION §0-2), then record the skew Allan deviation. This decides
   whether anything else is worth doing.
2. **Measure the geometry.** Enter the real transducer coordinates, and the
   effective path lengths from impulse-response arrival times.
3. **Reference calibration.** Use a hot-wire or vane anemometer at 3-5 speeds and
   enter the empirical gain_S and gain_M.
4. **Empirical scalar vector** from the thermal protocol (uniform warming),
   used in the soundspeed model.
5. **Skew tracking.** If the hardware shows skew drift, add a calibration that
   periodically mutes one speaker (a time-multiplexed reference) to separate
   DAC skew from flow, at the cost of bandwidth.
6. **Reciprocal path.** An external speaker or microphone on the
   opposite side would make along-path flow observable (time of flight in both
   directions). This is outside the "internal devices only" scope and would
   only be done as a separate experiment.
7. **Wider-band probing.** Use spread-spectrum (MLS/chirp) carriers to separate the
   direct and reflected arrivals in time, which reduces multipath bias.
8. **Adaptive carrier management.** Hop away from carriers that become
   unstable while running.
9. **Packaging.** A single-file installer and a frozen executable.
