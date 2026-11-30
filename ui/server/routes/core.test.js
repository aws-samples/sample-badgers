import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test, { after } from 'node:test';
import { S3Client } from '@aws-sdk/client-s3';
import { DynamoDBDocumentClient } from '@aws-sdk/lib-dynamodb';
import { mountCoreRoutes } from './core.js';

const tempRoot = mkdtempSync(join(tmpdir(), 'badgers-core-routes-'));
process.env.CHAT_LOGS_DIR = join(tempRoot, 'chat_sessions');
process.env.JOBS_TABLE_NAME = 'test-jobs';
process.env.S3_OUTPUT_BUCKET = 'test-output';

const routes = new Map();
const app = {
    get(path, handler) { routes.set(`GET ${path}`, handler); },
    post(path, handler) { routes.set(`POST ${path}`, handler); },
    put(path, handler) { routes.set(`PUT ${path}`, handler); },
    delete(path, handler) { routes.set(`DELETE ${path}`, handler); },
};

mountCoreRoutes(app, tempRoot);

function ownerDir(subject) {
    if (subject === 'local') return 'local';
    return createHash('sha256').update(subject).digest('hex').slice(0, 24);
}

function response() {
    return {
        statusCode: 200,
        body: undefined,
        status(code) { this.statusCode = code; return this; },
        json(body) { this.body = body; return this; },
    };
}

async function invoke(path, req) {
    const handler = routes.get(path);
    assert.ok(handler, `route ${path} is registered`);
    const res = response();
    await handler(req, res);
    return res;
}

after(() => rmSync(tempRoot, { recursive: true, force: true }));

test('chat transcript routes are scoped to the authenticated caller', async () => {
    const logRoot = process.env.CHAT_LOGS_DIR;
    const aliceDir = join(logRoot, ownerDir('alice-sub'));
    const bobDir = join(logRoot, ownerDir('bob-sub'));
    mkdirSync(aliceDir, { recursive: true });
    mkdirSync(bobDir, { recursive: true });
    writeFileSync(join(aliceDir, 'alice-session.log'), 'alice private transcript\n');
    writeFileSync(join(bobDir, 'bob-session.log'), 'bob private transcript\n');

    const list = await invoke('GET /api/chat-sessions', { user: { sub: 'alice-sub' } });
    assert.equal(list.statusCode, 200);
    assert.deepEqual(list.body, ['alice-session']);

    const foreignRead = await invoke('GET /api/chat-sessions/:sid', {
        user: { sub: 'alice-sub' },
        params: { sid: 'bob-session' },
    });
    assert.equal(foreignRead.statusCode, 404);
    assert.deepEqual(foreignRead.body, { error: 'Session not found' });

    const foreignTrace = await invoke('POST /api/observability', {
        user: { sub: 'alice-sub' },
        body: { session_id: 'bob-session' },
    });
    assert.equal(foreignTrace.statusCode, 404);
    assert.deepEqual(foreignTrace.body, { error: 'Session not found' });
});

test('evaluator routes are scoped to the authenticated caller and never accept an S3 key', async () => {
    const objects = new Map([
        ['alice-eval/full_text_specialist/result.xml', '<alice-private-document/>'],
        ['bob-eval/full_text_specialist/result.xml', '<bob-private-document/>'],
        ['shared-eval/full_text_specialist/alice.xml', '<alice-shared-session-document/>'],
        ['shared-eval/full_text_specialist/bob.xml', '<bob-shared-session-document/>'],
        ['reports/other-owner/r1/report.html', '<html>not an evaluator result</html>'],
    ]);
    const writes = [];
    let rootListAttempted = false;
    const originalS3 = S3Client.prototype.send;
    const originalDdb = DynamoDBDocumentClient.prototype.send;
    DynamoDBDocumentClient.prototype.send = async function send(command) {
        const input = command.input;
        if (input.IndexName === 'owner-index') {
            assert.equal(input.ExpressionAttributeValues[':orchestrator'], 'orchestrator');
            const owner = input.ExpressionAttributeValues[':owner'];
            if (owner === 'alice-sub') {
                return {
                    Items: [
                        { job_id: 'alice-eval-job', session_id: 'alice-eval' },
                        { job_id: 'alice-shared-job', session_id: 'shared-eval' },
                    ],
                };
            }
            if (owner === 'bob-sub') {
                return {
                    Items: [
                        { job_id: 'bob-eval-job', session_id: 'bob-eval' },
                        { job_id: 'bob-shared-job', session_id: 'shared-eval' },
                    ],
                };
            }
            return { Items: [] };
        }
        if (input.ExpressionAttributeValues?.[':jid'] === 'alice-eval-job') {
            return {
                Items: [
                    { job_id: 'alice-eval-job', subtask_id: 'orchestrator', owner_sub: 'alice-sub', session_id: 'alice-eval' },
                    {
                        job_id: 'alice-eval-job',
                        subtask_id: 'full-text#1',
                        result_s3_key: 's3://test-output/alice-eval/full_text_specialist/result.xml',
                    },
                ],
            };
        }
        if (input.ExpressionAttributeValues?.[':jid'] === 'bob-eval-job') {
            return {
                Items: [
                    { job_id: 'bob-eval-job', subtask_id: 'orchestrator', owner_sub: 'bob-sub', session_id: 'bob-eval' },
                    {
                        job_id: 'bob-eval-job',
                        subtask_id: 'full-text#1',
                        result_s3_key: 's3://test-output/bob-eval/full_text_specialist/result.xml',
                    },
                ],
            };
        }
        if (input.ExpressionAttributeValues?.[':jid'] === 'alice-shared-job') {
            return {
                Items: [
                    { job_id: 'alice-shared-job', subtask_id: 'orchestrator', owner_sub: 'alice-sub', session_id: 'shared-eval' },
                    {
                        job_id: 'alice-shared-job',
                        subtask_id: 'full-text#1',
                        result_s3_key: 's3://test-output/shared-eval/full_text_specialist/alice.xml',
                    },
                ],
            };
        }
        if (input.ExpressionAttributeValues?.[':jid'] === 'bob-shared-job') {
            return {
                Items: [
                    { job_id: 'bob-shared-job', subtask_id: 'orchestrator', owner_sub: 'bob-sub', session_id: 'shared-eval' },
                    {
                        job_id: 'bob-shared-job',
                        subtask_id: 'full-text#1',
                        result_s3_key: 's3://test-output/shared-eval/full_text_specialist/bob.xml',
                    },
                ],
            };
        }
        return { Items: [] };
    };
    S3Client.prototype.send = async function send(command) {
        const input = command.input;
        if (command.constructor.name === 'ListObjectsV2Command') {
            if (!input.Prefix) {
                rootListAttempted = true;
                return { CommonPrefixes: [{ Prefix: 'alice-eval/' }, { Prefix: 'bob-eval/' }] };
            }
            return {
                Contents: [...objects.entries()]
                    .filter(([key]) => key.startsWith(input.Prefix))
                    .map(([Key, Body]) => ({ Key, Size: Buffer.byteLength(Body) })),
                IsTruncated: false,
            };
        }
        if (command.constructor.name === 'GetObjectCommand') {
            const body = objects.get(input.Key);
            if (body === undefined) throw new Error('NoSuchKey');
            return { Body: { transformToString: async () => body } };
        }
        if (command.constructor.name === 'PutObjectCommand') {
            writes.push(input);
            objects.set(input.Key, input.Body);
            return {};
        }
        throw new Error(`Unexpected S3 command: ${command.constructor.name}`);
    };

    try {
        const list = await invoke('GET /api/eval/sessions', { user: { sub: 'alice-sub' } });
        assert.equal(list.statusCode, 200);
        assert.deepEqual(list.body, ['shared-eval', 'alice-eval']);
        assert.equal(rootListAttempted, false, 'the evaluator never lists the shared bucket root');

        const foreignSession = await invoke('GET /api/eval/sessions/:sid', {
            user: { sub: 'alice-sub' },
            params: { sid: 'bob-eval' },
        });
        assert.equal(foreignSession.statusCode, 404);
        assert.deepEqual(foreignSession.body, { error: 'Session not found' });

        const session = await invoke('GET /api/eval/sessions/:sid', {
            user: { sub: 'alice-sub' },
            params: { sid: 'alice-eval' },
        });
        assert.equal(session.statusCode, 200);
        assert.deepEqual(session.body.results, [{
            filename: 'result.xml',
            specialist: 'full_text_specialist',
            result_index: 0,
        }]);
        assert.equal('key' in session.body.results[0], false, 'the browser never receives an S3 key');

        const sharedSession = await invoke('GET /api/eval/sessions/:sid', {
            user: { sub: 'alice-sub' },
            params: { sid: 'shared-eval' },
        });
        assert.deepEqual(sharedSession.body.results.map(result => result.filename), ['alice.xml']);

        const foreignResult = await invoke('GET /api/eval/sessions/:sid/results/:resultIndex', {
            user: { sub: 'alice-sub' },
            params: { sid: 'bob-eval', resultIndex: '0' },
        });
        assert.equal(foreignResult.statusCode, 404);
        assert.deepEqual(foreignResult.body, { error: 'Session not found' });

        const ownResult = await invoke('GET /api/eval/sessions/:sid/results/:resultIndex', {
            user: { sub: 'alice-sub' },
            params: { sid: 'alice-eval', resultIndex: '0' },
        });
        assert.equal(ownResult.statusCode, 200);
        assert.deepEqual(ownResult.body, { content: '<alice-private-document/>' });
        const sharedResult = await invoke('GET /api/eval/sessions/:sid/results/:resultIndex', {
            user: { sub: 'alice-sub' },
            params: { sid: 'shared-eval', resultIndex: '0' },
        });
        assert.deepEqual(sharedResult.body, { content: '<alice-shared-session-document/>' });
        assert.equal(routes.has('GET /api/eval/result'), false, 'the arbitrary-key endpoint is removed');

        const foreignRating = await invoke('PUT /api/eval/sessions/:sid/ratings', {
            user: { sub: 'alice-sub' },
            params: { sid: 'bob-eval' },
            body: { result_index: 0, responses: { overall_accuracy: 'Perfect' } },
        });
        assert.equal(foreignRating.statusCode, 404);
        assert.equal(writes.length, 0, 'a foreign session is never writable');

        const ownRating = await invoke('PUT /api/eval/sessions/:sid/ratings', {
            user: { sub: 'alice-sub' },
            params: { sid: 'alice-eval' },
            body: { result_index: 0, responses: { overall_accuracy: 'Perfect' } },
        });
        assert.equal(ownRating.statusCode, 200);
        assert.deepEqual(ownRating.body, { ok: true });
        assert.equal(writes.length, 1);
        assert.equal(writes[0].Key, `evaluations/${ownerDir('alice-sub')}/alice-eval/session_evaluation.json`);
        assert.match(writes[0].Body, /result\.xml/);
    } finally {
        S3Client.prototype.send = originalS3;
        DynamoDBDocumentClient.prototype.send = originalDdb;
    }
});

test('job routes require the owner on the orchestrator record', async () => {
    const originalSend = DynamoDBDocumentClient.prototype.send;
    DynamoDBDocumentClient.prototype.send = async function send(command) {
        const input = command.input;
        if (input.IndexName === 'owner-index') {
            // A caller with a different Cognito subject has no candidate jobs,
            // even when they know another caller's doc_id.
            return { Items: input.ExpressionAttributeValues[':owner'] === 'alice-sub' ? [{ job_id: 'alice-job' }] : [] };
        }
        if (input.ExpressionAttributeValues?.[':jid'] === 'alice-job') {
            return {
                Items: [
                    { job_id: 'alice-job', subtask_id: 'orchestrator', owner_sub: 'alice-sub', doc_id: 'shared-doc', status: 'PENDING' },
                    { job_id: 'alice-job', subtask_id: 'page#1', status: 'COMPLETE', specialist: 'page' },
                ],
            };
        }
        return { Items: [] };
    };

    try {
        const foreignJob = await invoke('GET /api/jobs/:jobId', {
            user: { sub: 'bob-sub' },
            params: { jobId: 'alice-job' },
        });
        assert.equal(foreignJob.statusCode, 404);
        assert.deepEqual(foreignJob.body, { error: 'Job not found' });

        const foreignDocJobs = await invoke('GET /api/jobs', {
            user: { sub: 'bob-sub' },
            query: { doc_id: 'shared-doc' },
        });
        assert.equal(foreignDocJobs.statusCode, 200);
        assert.deepEqual(foreignDocJobs.body, { doc_id: 'shared-doc', jobs: [] });
    } finally {
        DynamoDBDocumentClient.prototype.send = originalSend;
    }
});
