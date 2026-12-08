// The wording of what the service reports. The backend sends codes with
// parameters (src/domain/messages.py); everything a person reads about them
// is written here, so another language is another copy of this file.

let reference = { damage_types: [], damage_zones: [] };

// Damage type and zone labels come from GET /reference
export function useReference(ref) {
  reference = ref;
}

export const ACTIONS = {
  replace: 'Replace',
  repair_heavy: 'Heavy repair',
  repair_light: 'Light repair',
  refinish: 'Refinish',
  allowance: 'Allowance',
  none: 'Not priced',
};

export const VERDICTS = {
  reasonable: 'Reasonable to bid',
  caution: 'Bid with caution',
  avoid: 'Best avoided',
};

export const SEGMENT_BASIS = { model: 'from the model', make: 'from the make', default: 'make not listed' };

// Part kinds of src/domain/parts.py
export const KINDS = {
  wheel: 'wheel',
  door: 'door',
  mirror: 'mirror',
  headlight: 'headlight',
  rear_light: 'rear light',
  bumper: 'bumper',
  fender: 'fender',
  quarter_panel: 'quarter panel',
  rocker_panel: 'rocker panel',
  window: 'window',
  license_plate: 'license plate',
  hood: 'hood',
  windscreen: 'windscreen',
  grille: 'grille',
  rear_glass: 'rear glass',
  trunk: 'trunk',
  roof: 'roof',
};

const regions = new Intl.DisplayNames(['en'], { type: 'region' });

export function countryName(code) {
  try {
    return regions.of(code) ?? code;
  } catch {
    return code;
  }
}

const kind = (code) => KINDS[code] ?? code;
const action = (code) => (ACTIONS[code] ?? code).toLowerCase();
const damage = (code) => (reference.damage_types.find((t) => t.value === code)?.label ?? code).toLowerCase();
const zone = (code) => (reference.damage_zones.find((z) => z.value === code)?.label ?? code).toLowerCase();
const usd = (value) => `$${Math.round(value).toLocaleString('en-US')}`;
const capitalise = (text) => text.charAt(0).toUpperCase() + text.slice(1);
const covering = (p) => `${damage(p.damage)} covering ${p.percent}% of the part`;

function summary(p) {
  const sentences = [];
  if (p.damaged_parts !== null) {
    sentences.push(p.damaged_parts === 0
      ? 'No damage was found in the photos.'
      : `Damage was found on ${p.damaged_parts} part${p.damaged_parts === 1 ? '' : 's'}.`);
  }
  if (p.expected_usd !== null) {
    sentences.push(`The repair is estimated at ${usd(p.expected_usd)} (${usd(p.low_usd)} to ${usd(p.high_usd)}).`);
    if (p.repair_ratio !== null) sentences.push(`That is ${Math.round(p.repair_ratio * 100)}% of the retail value.`);
  }
  return sentences.join(' ') || 'There are no results to sum up.';
}

const MESSAGES = {
  text: (p) => p.text,

  not_on_part: () => 'Damage not on a detected part, not priced',
  no_rule_applies: () => 'No repair rule applies',
  not_painted_left: () => 'Not painted; left as it is',
  action_for_damage: (p) => `${capitalise(action(p.action))}: ${covering(p)}`,
  replace_as_repair_unpriced: (p) => `Replace: ${covering(p)}; a ${action(p.repair)} of a ${kind(p.kind)} cannot be priced`,
  replace_cheaper: (p) => `Replace: ${covering(p)}; cheaper than a ${action(p.repair)} (about ${usd(p.repair_usd)})`,
  if_weak_damage_real: (p) => `${render(p.reason)}, if the low-confidence damage is real; the amount is what it adds to the ${action(p.adds_to)}`,
  allowance: (p) => p.description,

  scopes_tie: (p) => {
    const used = p.used ?? 'general prices';
    return `The car matches ${used} and ${p.others.join(', ')} equally; ${used} is used`;
  },
  no_part_price: (p) => `No price for a ${kind(p.kind)} for this vehicle; the part may be hard to source`,
  shipped_from_abroad: (p) => `Parts shipped from abroad: +${p.percent}% (${p.scope})`,
  price_variants: (p) => `Price spans ${p.variants.join(' or ')}`,
  no_oem: () => 'OEM not available; used and aftermarket only',
  no_labour: (p) => `No ${action(p.action)} time or body rate for ${kind(p.kind)}`,
  no_refinish: (p) => `No refinish time or paint rate for ${kind(p.kind)}`,
  no_paint_material: () => 'No paint material price',
  not_painted: (p) => `${capitalise(kind(p.kind))} is not painted`,
  maybe_same_part: () => 'May be the same part as another line, or one more of its kind; the photos cannot tell',
  no_rule: (p) => `No rule for ${damage(p.damage)} on ${kind(p.kind)}`,

  catalogue_empty: () => 'The cost catalogue is empty; load it with python -m src.cost seed',
  make_not_in_catalogue: (p) => `${p.make} is not in the catalogue; priced as ${p.segment}`,
  zone_not_seen: (p) => `The lot lists ${zone(p.zone)} damage, but no damage was found there in the photos; the estimate may be missing it`,

  template_summary: summary,
  no_model: () => 'No language model is set up for recommendations.',
  no_answer: (p) => `The language model gave no answer: ${p.error}`,
  answer_rejected: (p) => `The language model's answer was rejected: ${p.problem}`,
};

// The text of a message; an unknown code is shown as it is
export function render(message) {
  const write = MESSAGES[message.code];
  return write ? write(message.params ?? {}) : message.code;
}
