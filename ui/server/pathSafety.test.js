import assert from 'node:assert/strict';
import { join, resolve } from 'node:path';
import test from 'node:test';
import { isInside } from './pathSafety.js';

const root = resolve('logs-root');

test('isInside accepts strict descendants only', () => {
    assert.equal(isInside(root, join(root, 'owner')), true);
    assert.equal(isInside(root, join(root, 'owner', 'session.log')), true);
    assert.equal(isInside(root, root), false);
});

test('isInside rejects traversal, siblings sharing a name prefix and other roots', () => {
    assert.equal(isInside(root, resolve(root, '..', 'elsewhere')), false);
    assert.equal(isInside(root, resolve(root, '..')), false);
    assert.equal(isInside(root, `${root}-sibling`), false);
    assert.equal(isInside(root, join(`${root}-sibling`, 'owner')), false);
    assert.equal(isInside(join(root, 'a'), join(root, 'ab', 'x')), false);
});

test('isInside accepts a child whose name starts with two dots', () => {
    assert.equal(isInside(root, join(root, '..hidden')), true);
});
