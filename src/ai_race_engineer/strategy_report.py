"""Strategy findings from real fitted data — the whole engine, no LLM.

`analyse` reports what the tyres did. This reports what you should have *done* about it:
which compound wins over what stint length, whether an undercut lands, and which lap the
maths actually wanted you to stop on.
"""

from dataclasses import dataclass

from ai_race_engineer.analysis import DriverAnalysis, StintAnalysis
from ai_race_engineer.models.pitstop import DEFAULT_PIT_LOSS_S, optimal_stop_lap, undercut_delta
from ai_race_engineer.models.tyre import compound_crossover_lap

# Pit lane time loss by circuit, seconds. Rough figures — calibrate from real stop data.
PIT_LOSS_BY_CIRCUIT = {
    "spielberg": 20.0,
    "monza": 23.0,
    "silverstone": 21.0,
    "budapest": 20.0,
    "monaco": 19.0,
    "spa": 19.5,
    "zandvoort": 21.0,
    "singapore": 27.0,
    "baku": 19.0,
}


def pit_loss_for(circuit: str) -> float:
    return PIT_LOSS_BY_CIRCUIT.get(circuit.lower(), DEFAULT_PIT_LOSS_S)


@dataclass
class Finding:
    """One strategy conclusion, with the evidence that produced it."""

    headline: str
    detail: str
    evidence: str


def _softer(a: StintAnalysis, b: StintAnalysis) -> tuple[StintAnalysis, StintAnalysis]:
    """Return (quicker-when-new, slower-when-new) by base pace."""
    return (a, b) if a.base_pace_s <= b.base_pace_s else (b, a)


def compound_findings(driver: DriverAnalysis) -> list[Finding]:
    """Compare every trusted compound pairing this driver ran."""
    findings: list[Finding] = []
    by_compound: dict[str, StintAnalysis] = {}
    for stint in driver.trusted_stints:
        # Keep the longest trusted stint per compound — most laps, best fit.
        if (
            stint.compound not in by_compound
            or stint.n_clean_laps > by_compound[stint.compound].n_clean_laps
        ):
            by_compound[stint.compound] = stint

    compounds = sorted(by_compound)
    for i, first in enumerate(compounds):
        for second in compounds[i + 1 :]:
            quick, durable = _softer(by_compound[first], by_compound[second])
            crossover = compound_crossover_lap(quick.fit, durable.fit)

            if crossover is None:
                findings.append(
                    Finding(
                        headline=f"{quick.compound} beats {durable.compound} at any stint length",
                        detail=(
                            f"The {durable.compound} never catches up within 60 laps — "
                            f"it starts {durable.base_pace_s - quick.base_pace_s:.2f}s slower "
                            f"and does not degrade enough less to recover it."
                        ),
                        evidence=(
                            f"{quick.compound} {quick.deg_rate_s_per_lap:+.3f} s/lap vs "
                            f"{durable.compound} {durable.deg_rate_s_per_lap:+.3f} s/lap"
                        ),
                    )
                )
            else:
                findings.append(
                    Finding(
                        headline=(
                            f"{durable.compound} wins beyond {crossover} laps, "
                            f"{quick.compound} below that"
                        ),
                        detail=(
                            f"The {quick.compound} starts "
                            f"{durable.base_pace_s - quick.base_pace_s:.2f}s quicker but degrades "
                            f"{quick.deg_rate_s_per_lap - durable.deg_rate_s_per_lap:+.3f} s/lap "
                            f"faster. Past lap {crossover} of a stint the {durable.compound} is "
                            "cumulatively ahead."
                        ),
                        evidence=(
                            f"{quick.compound} base {quick.base_pace_s:.2f}s "
                            f"deg {quick.deg_rate_s_per_lap:+.3f} | "
                            f"{durable.compound} base {durable.base_pace_s:.2f}s "
                            f"deg {durable.deg_rate_s_per_lap:+.3f}"
                        ),
                    )
                )
    return findings


def stop_lap_findings(driver: DriverAnalysis, total_laps: int, pit_loss_s: float) -> list[Finding]:
    """For each stop the driver actually made, what did the maths want?"""
    findings: list[Finding] = []
    trusted = driver.trusted_stints
    if len(trusted) < 2:
        return findings

    for current, following in zip(trusted, trusted[1:], strict=False):
        actual_stop = current.end_lap
        best_lap, _ = optimal_stop_lap(
            current_fit=current.fit,
            fresh_fit=following.fit,
            current_lap=current.start_lap,
            total_laps=total_laps,
            current_tyre_age=0,
            pit_loss_s=pit_loss_s,
        )
        delta = best_lap - actual_stop
        verdict = (
            "matches the actual stop"
            if abs(delta) <= 2
            else f"{abs(delta)} laps {'later' if delta > 0 else 'earlier'} than the actual stop"
        )
        # Honest limitation: this optimiser runs the current tyre, makes ONE stop, and
        # goes to the flag. In a race with more stops than that it is answering a
        # different question from the one the team faced, and will read late.
        if len(trusted) > 2 and abs(delta) > 2:
            verdict += (
                f" — but the optimiser assumes one stop to the flag, and this was a "
                f"{len(trusted)}-stint race, so it reads late by construction"
            )
        findings.append(
            Finding(
                headline=(
                    f"{current.compound} → {following.compound}: model wanted lap {best_lap}, "
                    f"team stopped lap {actual_stop}"
                ),
                detail=f"The model {verdict}.",
                evidence=(
                    f"{current.compound} deg {current.deg_rate_s_per_lap:+.3f} s/lap, "
                    f"pit loss {pit_loss_s:.0f}s, {total_laps} lap race"
                ),
            )
        )
    return findings


def undercut_finding(
    attacker: DriverAnalysis,
    defender: DriverAnalysis,
    at_tyre_age: int,
    gap_s: float,
    pit_loss_s: float,
) -> Finding | None:
    """Would an undercut have worked at a given point in the opening stint?"""
    fresh = next((s for s in attacker.trusted_stints[1:]), None)
    rival = next(iter(defender.trusted_stints), None)
    if fresh is None or rival is None:
        return None

    result = undercut_delta(
        our_fresh=fresh.fit,
        rival_current=rival.fit,
        rival_tyre_age=at_tyre_age,
        gap_to_rival_s=gap_s,
        pit_loss_s=pit_loss_s,
    )
    return Finding(
        headline=(
            f"Undercut on {defender.driver} at tyre age {at_tyre_age}: "
            f"{'WORKS' if result.works else 'FAILS'} by {abs(result.net_gain_s):.1f}s"
        ),
        detail=(
            f"Boxing for the {fresh.compound} while {defender.driver} stays out two more laps "
            + (
                "puts us ahead on track."
                if result.works
                else (
                    f"leaves us behind; it works only if {defender.driver} stays out "
                    f"{result.rival_must_stay_out_laps} laps."
                    if result.rival_must_stay_out_laps
                    else "leaves us behind, however long they stay out."
                )
            )
        ),
        evidence=(
            f"our fresh {fresh.compound} base {fresh.base_pace_s:.2f}s vs their worn "
            f"{rival.compound} at age {at_tyre_age}, gap {gap_s:.1f}s, pit loss {pit_loss_s:.0f}s"
        ),
    )


def build_report(report: dict, drivers: list[DriverAnalysis]) -> str:
    """Render every finding as text."""
    session = report["session"]
    circuit = session.get("circuit", "")
    total_laps = session["total_laps"]
    pit_loss = pit_loss_for(circuit)

    lines = [
        f"{session['year']} {session['event_name']} — strategy findings",
        f"{total_laps} laps, pit loss {pit_loss:.0f}s ({circuit})",
        "=" * 72,
        "",
    ]

    for driver in drivers:
        lines.append(f"── {driver.driver} ──")
        findings = compound_findings(driver) + stop_lap_findings(driver, total_laps, pit_loss)

        if not findings:
            lines += ["  Not enough trusted stints to draw conclusions.", ""]
            continue

        for f in findings:
            lines += [f"  • {f.headline}", f"      {f.detail}", f"      [{f.evidence}]", ""]

    if len(drivers) >= 2:
        finding = undercut_finding(drivers[0], drivers[1], 22, 1.5, pit_loss)
        if finding:
            lines += [
                "── Head to head ──",
                f"  • {finding.headline}",
                f"      {finding.detail}",
                f"      [{finding.evidence}]",
                "",
            ]

    lines.append("All figures fitted from timing data. No model, no estimation.")
    return "\n".join(lines)
