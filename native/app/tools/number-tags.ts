import {
    Bounds,
    IntIntervalType,
    IntervalType,
    NumberPrimitive,
    Type,
    intInterval,
    isNumericLiteral,
    isSubsetOf,
} from '@chainner/navi';

export const explainNumber = (n: NumberPrimitive): string => {
    if (n.type === 'number') return 'a number';
    if (n.type === 'literal') return `the number ${n.value}`;

    const kind = n.type === 'int-interval' ? 'an integer' : 'a number';
    if (n.min === -Infinity && n.max === Infinity) return kind;
    if (n.min === -Infinity) return `${kind} that is at most ${n.max}`;
    if (n.max === Infinity) return `${kind} that is at least ${n.min}`;
    return `${kind} between ${n.min} and ${n.max}`;
};

export const getSimplifiedNumberRange = (type: Type): IntIntervalType | IntervalType | undefined => {
    if (type.underlying === 'number') {
        if (type.type === 'interval' || type.type === 'int-interval') {
            return type;
        }
        if (type.type === 'non-int-interval') {
            if (Number.isFinite(type.min) && Number.isFinite(type.max)) {
                return new IntervalType(type.min, type.max, Bounds.Inclusive);
            }
            return new IntervalType(type.min, type.max, Bounds.Exclusive);
        }
    }
    if (type.underlying === 'union') {
        let min = Infinity;
        let max = -Infinity;

        for (const item of type.items) {
            if (item.underlying === 'number') {
                if (item.type === 'literal') {
                    const { value } = item;
                    if (Number.isNaN(value)) {
                        // we don't deal with nan
                        return undefined;
                    }
                    min = Math.min(min, value);
                    max = Math.max(max, value);
                } else if (item.type === 'number') {
                    // we don't deal with all numbers
                    return undefined;
                } else {
                    min = Math.min(min, item.min);
                    max = Math.max(max, item.max);
                }
            } else {
                return undefined;
            }
        }

        if (min < max) {
            if (isSubsetOf(type, intInterval(-Infinity, Infinity))) {
                return new IntIntervalType(min, max);
            }
            return new IntervalType(min, max, Bounds.Inclusive);
        }
    }
};

const collectNumericLiterals = (type: Type, maximum = 4): number[] | undefined => {
    const set = new Set<number>();

    const items = type.underlying === 'union' ? type.items : [type];
    for (const item of items) {
        if (item.underlying === 'number') {
            if (item.type === 'literal') {
                set.add(item.value);
                if (set.size > maximum) {
                    return undefined;
                }
            } else if (item.type === 'int-interval') {
                const count = item.max - item.min + 1;
                if (!Number.isFinite(count) || count + set.size > maximum) {
                    return undefined;
                }
                for (let offset = 0; offset < count; offset += 1) {
                    set.add(item.min + offset);
                }
            } else {
                return undefined;
            }
        } else {
            return undefined;
        }
    }

    const list = [...set];
    list.sort((a, b) => a - b);
    return list;
};

export const formatNumber = (n: number): string => {
    if (Number.isNaN(n)) return 'nan';
    if (n === Infinity) return 'inf';
    if (n === -Infinity) return '-inf';
    if (Number.isInteger(n)) return n.toString();

    const dotPosition = Math.ceil(Math.log10(Math.abs(n)));
    const digits = Math.max(dotPosition + 2, 5);
    const rounded = digits < 18 ? Number(n.toExponential(digits)) : n;
    return rounded.toString();
};

export interface NumericTypeTag {
    value: string;
    tooltip?: string;
}

export const getNumericTypeTag = (type: Type): NumericTypeTag | undefined => {
    if (isNumericLiteral(type)) return { value: type.toString() };

    const numberLiterals = collectNumericLiterals(type, 4);
    if (numberLiterals) {
        return { value: numberLiterals.map(formatNumber).join(' | ') };
    }

    const range = getSimplifiedNumberRange(type);
    if (!range) return undefined;

    const tooltip = explainNumber(range);
    const { min, max } = range;
    const prefix = range.type === 'int-interval' ? 'int ' : '';
    if (Number.isFinite(min) && Number.isFinite(max)) {
        return { value: `${prefix}${formatNumber(min)}..${formatNumber(max)}`, tooltip };
    }
    if (Number.isFinite(min) && max === Infinity) {
        const op = range.type === 'interval' && range.minExclusive ? '>' : '≥';
        return { value: `${prefix}${op} ${formatNumber(min)}`, tooltip };
    }
    if (min === -Infinity && Number.isFinite(max)) {
        const op = range.type === 'interval' && range.maxExclusive ? '<' : '≤';
        return { value: `${prefix}${op} ${formatNumber(max)}`, tooltip };
    }
    return undefined;
};
