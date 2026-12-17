import { isAbsolute, relative, sep } from 'path';

/**
 * True when `child` is strictly inside `parent` (not equal to it).
 *
 * Compares with path.relative instead of startsWith(parent + '/'), which
 * never matches on Windows (backslash separators) and would accept a sibling
 * that merely shares a name prefix if the separator were dropped.
 */
export function isInside(parent, child) {
    const rel = relative(parent, child);
    return rel !== ''
        && rel !== '..'
        && !rel.startsWith('..' + sep)
        && !isAbsolute(rel);
}
