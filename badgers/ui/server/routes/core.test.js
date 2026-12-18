import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test, { after } from 'node:test';
import { S3Client } from '@aws-sdk/client-s3';
import { CloudWatchLogsClient } from '@aws-sdk/client-cloudwatch-logs';
import { DynamoDBDocumentClient } from '@aws-sdk/lib-dynamodb';
import { chatRequestFingerprint, mountCoreRoutes, parseEnabledTools, parseTurnId } from './core.js';
import { mountAdminRoutes } from './admin.js';

const tempRoot = mkdtempSync(join(tmpdir(), 'badgers-core-routes-'));
process.env.CHAT_LOGS_DIR = join(tempRoot, 'chat_sessions');
process.env.JOBS_TABLE_NAME = 'test-jobs';
process.env.CHAT_TURN_LEDGER_TABLE_NAME = 'test-chat-turns';
process.env.AGENTCORE_RUNTIME_WEBSOCKET_ARN = 'arn:aws:bedrock-agentcore:us-west-2:123456789012:runtime/test';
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

    const ownRead = await invoke('GET /api/chat-sessions/:sid', {
        user: { sub: 'alice-sub' }, params: { sid: 'alice-session' },
    });
    assert.deepEqual(ownRead.body, { content: 'alice private transcript\n' });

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

test('chat lists and reads regular transcript files only', async t => {
    const user = { sub: 'transcript-test' };
    const dir = join(process.env.CHAT_LOGS_DIR, ownerDir(user.sub));
    mkdirSync(dir, { recursive: true });
    const regular = join(dir, 'original.log');
    writeFileSync(regular, 'fixture');
    try { symlinkSync(regular, join(dir, 'alias.log')); }
    catch (error) { if (error.code === 'EPERM') return t.skip('symlinks unavailable'); throw error; }
    const list = await invoke('GET /api/chat-sessions', { user });
    assert.deepEqual(list.body, ['original']);
    const alias = await invoke('GET /api/chat-sessions/:sid', { user, params: { sid: 'alias' } });
    assert.equal(alias.statusCode, 403);
});

test('admin config GET and PUT select existing JSON entries from the same listing', async () => {
    const dir = join(tempRoot, 'deployment', 's3_files', 'admin-test');
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'settings.json'), '{"version":1}');
    writeFileSync(join(dir, 'notes.txt'), 'fixture');
    const handlers = new Map();
    const register = (path, ...middleware) => handlers.set(path, middleware.at(-1));
    mountAdminRoutes({ get: register, use: register, put() {}, post() {} }, tempRoot);
    const listing = response();
    await handlers.get('/api/s3-configs')({}, listing);
    assert.ok(listing.body.includes('admin-test/settings.json'));
    assert.ok(!listing.body.includes('admin-test/notes.txt'));
    const request = async (method, path, body = {}) => {
        const res = response();
        await handlers.get('/api/s3-configs/')({ method, path, body }, res);
        return res;
    };
    assert.equal((await request('PUT', '/admin-test/settings.json', { content: { version: 2 } })).statusCode, 200);
    assert.deepEqual((await request('GET', '/admin-test/settings.json')).body.content, { version: 2 });
    assert.equal((await request('PUT', '/admin-test/notes.txt')).statusCode, 404);
    assert.equal((await request('GET', '/%')).statusCode, 400);
    assert.equal(readFileSync(join(dir, 'notes.txt'), 'utf8'), 'fixture');
});

test('specialist editor lists and edits wizard-created Inline Lambda specialists', async () => {
    const builtinManifestDir = join(tempRoot, 'deployment', 's3_files', 'manifests');
    const builtinPromptDir = join(tempRoot, 'deployment', 's3_files', 'prompts', 'builtin_example');
    const customManifestDir = join(tempRoot, 'deployment', 'custom_specialists', 'manifests');
    const customPromptDir = join(tempRoot, 'deployment', 'custom_specialists', 'prompts', 'custom_example');
    mkdirSync(builtinManifestDir, { recursive: true });
    mkdirSync(builtinPromptDir, { recursive: true });
    mkdirSync(customManifestDir, { recursive: true });
    mkdirSync(customPromptDir, { recursive: true });

    writeFileSync(join(builtinManifestDir, 'builtin_example.json'), JSON.stringify({
        specialist: { prompt_files: ['gestalt.xml'] },
    }));
    writeFileSync(join(builtinPromptDir, 'gestalt.xml'), '<builtin/>');
    writeFileSync(join(customManifestDir, 'custom_example.json'), JSON.stringify({
        specialist: { prompt_files: ['gestalt.xml'] },
    }));
    writeFileSync(join(customPromptDir, 'gestalt.xml'), '<custom-original/>');

    const catalog = await invoke('GET /api/specialists', {});
    assert.equal(catalog.statusCode, 200);
    assert.deepEqual(catalog.body, [
        { name: 'builtin_example', source: 'built_in' },
        { name: 'custom_example', source: 'custom_inline', implementation: 'inline_lambda' },
    ]);

    const prompt = await invoke('GET /api/specialists/:name/prompts', {
        params: { name: 'custom_example' },
    });
    assert.equal(prompt.statusCode, 200);
    assert.deepEqual(prompt.body, {
        source: 'custom_inline',
        prompts: { 'gestalt.xml': '<custom-original/>' },
    });

    const save = await invoke('PUT /api/specialists/:name/prompts', {
        params: { name: 'custom_example' },
        body: {
            'gestalt.xml': '<custom-updated/>',
            '../outside.xml': '<must-not-write/>',
        },
    });
    assert.equal(save.statusCode, 200);
    assert.deepEqual(save.body, { ok: true, source: 'custom_inline' });
    assert.equal(readFileSync(join(customPromptDir, 'gestalt.xml'), 'utf-8'), '<custom-updated/>');
});

test('evaluator routes are scoped to the authenticated caller and never accept an S3 key', async () => {
    const objects = new Map([
        ['alice-eval/full_text_specialist/result.xml', '<alice-private-document/>'],
        ['alice-eval/keyword_topic_specialist/keywords.json', '{"topics":["private"]}'],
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
                    {
                        job_id: 'alice-eval-job',
                        subtask_id: 'keyword-topic#page_001',
                        result_s3_key: 's3://test-output/alice-eval/keyword_topic_specialist/keywords.json',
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
        assert.deepEqual(session.body.results, [
            {
                artifact_id: createHash('sha256').update('alice-eval/full_text_specialist/result.xml').digest('hex').slice(0, 24),
                filename: 'result.xml',
                specialist: 'full_text_specialist',
                page_number: '1',
                output_type: 'xml',
                result_index: 0,
            },
            {
                artifact_id: createHash('sha256').update('alice-eval/keyword_topic_specialist/keywords.json').digest('hex').slice(0, 24),
                filename: 'keywords.json',
                specialist: 'keyword_topic_specialist',
                page_number: '1',
                output_type: 'json',
                result_index: 1,
            },
        ]);
        assert.deepEqual(session.body.run, { artifact_count: 2, specialist_count: 2, page_count: 1 });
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
        const jsonResult = await invoke('GET /api/eval/sessions/:sid/results/:resultIndex', {
            user: { sub: 'alice-sub' },
            params: { sid: 'alice-eval', resultIndex: '1' },
        });
        assert.deepEqual(jsonResult.body, { content: '{"topics":["private"]}' });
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

        // A session id that could steer the key (a path, a space, the wrong length) is refused
        // before anything is looked up or written.
        for (const sid of ['../bob-eval', 'alice-eval/../bob-eval', 'alice-eval/x', 'a b', 'x'.repeat(129)]) {
            const hostile = await invoke('PUT /api/eval/sessions/:sid/ratings', {
                user: { sub: 'alice-sub' },
                params: { sid },
                body: { result_index: 0, responses: { overall_accuracy: 'Perfect' } },
            });
            assert.equal(hostile.statusCode, 400, `session id ${JSON.stringify(sid.slice(0, 24))} is refused`);
        }
        // What is stored is a few short answers: an object, and not an oversized one.
        for (const responses of [['not', 'an', 'object'], 'text', null]) {
            const wrongShape = await invoke('PUT /api/eval/sessions/:sid/ratings', {
                user: { sub: 'alice-sub' }, params: { sid: 'alice-eval' }, body: { result_index: 0, responses },
            });
            assert.equal(wrongShape.statusCode, 400);
        }
        const oversized = await invoke('PUT /api/eval/sessions/:sid/ratings', {
            user: { sub: 'alice-sub' },
            params: { sid: 'alice-eval' },
            body: { result_index: 0, responses: { notes: 'x'.repeat(70 * 1024) } },
        });
        assert.equal(oversized.statusCode, 413);
        assert.deepEqual(oversized.body, { error: 'Evaluation responses are too large' });
        assert.equal(writes.length, 1, 'none of the refused requests wrote anything');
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
                    {
                        job_id: 'alice-job', subtask_id: 'orchestrator', owner_sub: 'alice-sub', doc_id: 'shared-doc', status: 'PENDING',
                        tool_scope: { version: 1, source: 'chat_ui', requested_mode: 'restricted', requested_targets: ['table'], effective_targets: ['table'], unavailable_requested_targets: [], config_release: 'releases/r1' },
                    },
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

        const ownJob = await invoke('GET /api/jobs/:jobId', {
            user: { sub: 'alice-sub' },
            params: { jobId: 'alice-job' },
        });
        assert.equal(ownJob.statusCode, 200);
        assert.deepEqual(ownJob.body.tool_scope.effective_targets, ['table']);
        assert.equal(ownJob.body.tool_scope.config_release, 'releases/r1');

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

test('deleting a job removes its rows, report, package and result files, and only the callers own', async () => {
    const owner = ownerDir('alice-sub');
    const bucketUri = key => `s3://test-output/${key}`;
    const rows = [
        { job_id: 'job1', subtask_id: 'orchestrator', owner_sub: 'alice-sub', report_id: 'job1', status: 'COMPLETE' },
        { job_id: 'job1', subtask_id: 'pdf#1', status: 'COMPLETE', result_s3_key: bucketUri('temp/sess/page_001.b64') },
        { job_id: 'job1', subtask_id: 'native-pdf', status: 'COMPLETE', result_s3_key: bucketUri('sess/native_pdf/page_plan.json') },
        { job_id: 'job1', subtask_id: 'table#1', status: 'COMPLETE', result_s3_key: bucketUri('sess/table/t.xml') },
        { job_id: 'job1', subtask_id: 'evil#1', status: 'COMPLETE', result_s3_key: bucketUri('reports/someone-else/x/manifest.json') },
        { job_id: 'job1', subtask_id: 'evil#2', status: 'COMPLETE', result_s3_key: bucketUri('sess/../other/x.xml') },
        { job_id: 'job1', subtask_id: 'evil#3', status: 'COMPLETE', result_s3_key: 's3://another-bucket/x.xml' },
    ];
    const bucket = new Set([
        'temp/sess/page_001.b64', 'temp/sess/page_002.b64', 'sess/table/t.xml', 'sess/table/unrelated.xml',
        'sess/native_pdf/page_plan.json', 'sess/native_pdf/page_001.xml', 'sess/native_pdf/page_001.preview.jpg',
        `reports/${owner}/job1/manifest.json`, `reports/${owner}/job1/pages/page-1.jpg`,
        `documents/${owner}/job1/document_manifest.xml`, 'reports/someone-else/x/manifest.json',
    ]);
    const deletedRows = [];
    const originalDdb = DynamoDBDocumentClient.prototype.send;
    const originalS3 = S3Client.prototype.send;
    DynamoDBDocumentClient.prototype.send = async function send(command) {
        const input = command.input;
        if (command.constructor.name === 'DeleteCommand') { deletedRows.push(input.Key.subtask_id); return {}; }
        return { Items: input.ExpressionAttributeValues?.[':jid'] === 'job1' ? rows : [] };
    };
    S3Client.prototype.send = async function send(command) {
        const input = command.input;
        if (command.constructor.name === 'ListObjectsV2Command') {
            return { Contents: [...bucket].filter(key => key.startsWith(input.Prefix)).map(Key => ({ Key })), IsTruncated: false };
        }
        for (const { Key } of input.Delete.Objects) bucket.delete(Key);
        return {};
    };
    try {
        const foreign = await invoke('DELETE /api/jobs/:jobId', { user: { sub: 'bob-sub' }, params: { jobId: 'job1' }, query: {} });
        assert.equal(foreign.statusCode, 404);
        assert.equal(deletedRows.length, 0);
        assert.equal(bucket.size, 11, 'nothing is removed for another caller');

        const res = await invoke('DELETE /api/jobs/:jobId', { user: { sub: 'alice-sub' }, params: { jobId: 'job1' }, query: {} });
        assert.equal(res.statusCode, 200);
        assert.equal(res.body.deleted_rows, 7);
        assert.equal(deletedRows.at(-1), 'orchestrator', 'the job-level row goes last');
        assert.deepEqual([...bucket].sort(), ['reports/someone-else/x/manifest.json', 'sess/table/unrelated.xml']);

        const bad = await invoke('DELETE /api/jobs/:jobId', { user: { sub: 'alice-sub' }, params: { jobId: '../x' }, query: {} });
        assert.equal(bad.statusCode, 400);
    } finally {
        DynamoDBDocumentClient.prototype.send = originalDdb;
        S3Client.prototype.send = originalS3;
    }
});

test('a running job is not deleted unless forced', async () => {
    const rows = [
        { job_id: 'job2', subtask_id: 'orchestrator', owner_sub: 'alice-sub' },
        { job_id: 'job2', subtask_id: 'table#1', status: 'RUNNING' },
    ];
    const deleted = [];
    const originalDdb = DynamoDBDocumentClient.prototype.send;
    const originalS3 = S3Client.prototype.send;
    DynamoDBDocumentClient.prototype.send = async function send(command) {
        if (command.constructor.name === 'DeleteCommand') { deleted.push(command.input.Key.subtask_id); return {}; }
        return { Items: rows };
    };
    S3Client.prototype.send = async function send(command) {
        return command.constructor.name === 'ListObjectsV2Command' ? { Contents: [], IsTruncated: false } : {};
    };
    try {
        const refused = await invoke('DELETE /api/jobs/:jobId', { user: { sub: 'alice-sub' }, params: { jobId: 'job2' }, query: {} });
        assert.equal(refused.statusCode, 409);
        assert.equal(deleted.length, 0);
        const forced = await invoke('DELETE /api/jobs/:jobId', { user: { sub: 'alice-sub' }, params: { jobId: 'job2' }, query: { force: '1' } });
        assert.equal(forced.statusCode, 200);
        assert.equal(deleted.length, 2);
    } finally {
        DynamoDBDocumentClient.prototype.send = originalDdb;
        S3Client.prototype.send = originalS3;
    }
});

test('a specialist output is served only from the callers own report, by position', async () => {
    const prefix = `reports/${ownerDir('alice-sub')}/rep1/`;
    const outputKey = `${prefix}pages/page-1-specialist-01-table.xml`;
    const objects = new Map();
    const manifest = (extra = {}) => ({
        owner_sub: 'alice-sub',
        report_id: 'rep1',
        manifest_key: `${prefix}manifest.json`,
        html_key: `${prefix}report.html`,
        pages: [{
            page_number: '1',
            image_key: `${prefix}pages/page-1.jpg`,
            spine_key: `${prefix}pages/page-1.xml`,
            specialists: [{ name: 'table', output_key: outputKey }, { name: 'keyword', output_key: '' }],
            ...extra,
        }],
    });
    objects.set(`${prefix}manifest.json`, JSON.stringify(manifest()));
    objects.set(outputKey, '<response specialist="table"/>');

    const original = S3Client.prototype.send;
    S3Client.prototype.send = async function send(command) {
        const body = objects.get(command.input.Key);
        if (body === undefined) throw new Error('NoSuchKey');
        return { Body: { transformToString: async () => body, transformToByteArray: async () => Buffer.from(body) } };
    };
    const binary = () => ({
        statusCode: 200, headers: {}, body: undefined, headersSent: false,
        status(code) { this.statusCode = code; return this; },
        json(body) { this.body = body; return this; },
        setHeader(key, value) { this.headers[key] = value; },
        send(body) { this.body = body; return this; },
    });
    const path = 'GET /api/reports/:reportId/pages/:pageNumber/specialists/:specialistIndex/output';
    const call = async (sub, specialistIndex) => {
        const res = binary();
        await routes.get(path)({ user: { sub }, params: { reportId: 'rep1', pageNumber: '1', specialistIndex } }, res);
        return res;
    };
    try {
        const ok = await call('alice-sub', '0');
        assert.equal(ok.statusCode, 200);
        assert.equal(Buffer.from(ok.body).toString(), '<response specialist="table"/>');
        assert.match(ok.headers['Content-Type'], /xml/);

        assert.equal((await call('alice-sub', '1')).statusCode, 404, 'an output that was not retained');
        assert.equal((await call('alice-sub', '7')).statusCode, 404, 'no such specialist');
        assert.equal((await call('alice-sub', '../0')).statusCode, 400, 'the index is a number, not a path');
        assert.equal((await call('bob-sub', '0')).statusCode, 404, 'a different users report is not found');

        objects.set(`${prefix}manifest.json`, JSON.stringify(manifest({
            specialists: [{ name: 'table', output_key: 'reports/someone-else/rep1/x.xml' }],
        })));
        assert.equal((await call('alice-sub', '0')).statusCode, 500, 'a key outside the report prefix is refused');
    } finally {
        S3Client.prototype.send = original;
    }
});

test('a report made of native pages, which have no page image, still loads', async () => {
    const prefix = `reports/${ownerDir('alice-sub')}/rep2/`;
    const outputKey = `${prefix}pages/page-1-specialist-01-xlsx.xml`;
    const objects = new Map();
    const manifest = (page = {}) => ({
        owner_sub: 'alice-sub',
        report_id: 'rep2',
        manifest_key: `${prefix}manifest.json`,
        html_key: `${prefix}report.html`,
        pages: [{
            page_number: '1',
            processing_mode: 'native_xlsx',
            image_key: '',
            enhanced_image_key: '',
            spine_key: `${prefix}pages/page-1.xml`,
            specialists: [{ name: 'xlsx_processor', output_key: outputKey }],
            ...page,
        }],
    });
    objects.set(`${prefix}manifest.json`, JSON.stringify(manifest()));
    objects.set(outputKey, '<response specialist="xlsx_processor"/>');

    const original = S3Client.prototype.send;
    S3Client.prototype.send = async function send(command) {
        const body = objects.get(command.input.Key);
        if (body === undefined) throw new Error('NoSuchKey');
        return { Body: { transformToString: async () => body, transformToByteArray: async () => Buffer.from(body) } };
    };
    const response = () => ({
        statusCode: 200, headers: {}, body: undefined, headersSent: false,
        status(code) { this.statusCode = code; return this; },
        json(body) { this.body = body; return this; },
        setHeader(key, value) { this.headers[key] = value; },
        send(body) { this.body = body; return this; },
    });
    const get = async (path, params) => {
        const res = response();
        await routes.get(path)({ user: { sub: 'alice-sub' }, params: { reportId: 'rep2', pageNumber: '1', ...params } }, res);
        return res;
    };
    const output = 'GET /api/reports/:reportId/pages/:pageNumber/specialists/:specialistIndex/output';
    const image = 'GET /api/reports/:reportId/pages/:pageNumber/image';
    try {
        const ok = await get(output, { specialistIndex: '0' });
        assert.equal(ok.statusCode, 200, 'an empty image_key is not an invalid manifest');
        assert.equal((await get(image, {})).statusCode, 404, 'a native page has no image to serve');

        objects.set(`${prefix}manifest.json`, JSON.stringify(manifest({ image_key: 'reports/someone-else/rep2/x.jpg' })));
        assert.equal((await get(output, { specialistIndex: '0' })).statusCode, 500, 'a named image outside the report is still refused');

        objects.set(`${prefix}manifest.json`, JSON.stringify(manifest({ workbook_pictures: [{ image_key: `${prefix}pages/page-1-picture-1.png` }] })));
        assert.equal((await get(output, { specialistIndex: '0' })).statusCode, 200, 'a picture kept inside the report is accepted');
        objects.set(`${prefix}manifest.json`, JSON.stringify(manifest({ workbook_pictures: [{ image_key: 'reports/someone-else/rep2/p.png' }] })));
        assert.equal((await get(output, { specialistIndex: '0' })).statusCode, 500, 'a picture outside the report is refused');
    } finally {
        S3Client.prototype.send = original;
    }
});

test('report catalog metadata and its first-page thumbnail are caller-scoped', async () => {
    const prefix = `reports/${ownerDir('alice-sub')}/report-catalog-1/`;
    const objects = new Map([
        [`${prefix}manifest.json`, JSON.stringify({
            owner_sub: 'alice-sub',
            report_id: 'report-catalog-1',
            manifest_key: `${prefix}manifest.json`,
            html_key: `${prefix}report.html`,
            pages: [{ page_number: '1', image_key: `${prefix}pages/page-1.jpg`, spine_key: `${prefix}pages/page-1.xml` }],
        })],
        [`${prefix}pages/page-1.jpg`, 'FIRST_PAGE_BYTES'],
    ]);
    const originalDdb = DynamoDBDocumentClient.prototype.send;
    const originalS3 = S3Client.prototype.send;
    DynamoDBDocumentClient.prototype.send = async function send(command) {
        if (command.input.IndexName !== 'owner-index') return { Items: [] };
        return {
            Items: [{
                report_id: 'report-catalog-1',
                report_title: 'Quarterly policy.v2.PDF',
                report_created_at: '2026-12-11T16:20:00Z',
                report_page_count: 4,
            }],
        };
    };
    S3Client.prototype.send = async function send(command) {
        const body = objects.get(command.input.Key);
        if (body === undefined) throw new Error('NoSuchKey');
        return {
            Body: {
                transformToString: async () => body,
                transformToByteArray: async () => Buffer.from(body),
            },
        };
    };
    const binaryResponse = () => ({
        statusCode: 200,
        headers: {},
        body: undefined,
        headersSent: false,
        status(code) { this.statusCode = code; return this; },
        json(body) { this.body = body; return this; },
        setHeader(key, value) { this.headers[key] = value; },
        send(body) { this.body = body; return this; },
        end() { this.ended = true; return this; },
    });
    try {
        const list = await invoke('GET /api/reports', { user: { sub: 'alice-sub' } });
        assert.deepEqual(list.body.reports, [{
            report_id: 'report-catalog-1',
            title: 'Quarterly policy.v2.PDF',
            document_name: 'Quarterly policy.v2.PDF',
            document_type: 'PDF',
            created_at: '2026-12-11T16:20:00Z',
            page_count: 4,
            doc_id: '',
            session_id: '',
        }]);

        const thumbnail = binaryResponse();
        await routes.get('GET /api/reports/:reportId/thumbnail')({
            user: { sub: 'alice-sub' },
            params: { reportId: 'report-catalog-1' },
        }, thumbnail);
        assert.equal(thumbnail.statusCode, 200);
        assert.equal(String(thumbnail.body), 'FIRST_PAGE_BYTES');
        assert.match(thumbnail.headers['Content-Type'], /image\/jpeg/);

        const foreign = binaryResponse();
        await routes.get('GET /api/reports/:reportId/thumbnail')({
            user: { sub: 'bob-sub' },
            params: { reportId: 'report-catalog-1' },
        }, foreign);
        assert.equal(foreign.statusCode, 404);
    } finally {
        DynamoDBDocumentClient.prototype.send = originalDdb;
        S3Client.prototype.send = originalS3;
    }
});

test('workbook pictures are served by position from the callers own report only', async () => {
    const prefix = `reports/${ownerDir('alice-sub')}/rep3/`;
    const pictureKey = `${prefix}pages/page-1-picture-1.png`;
    const svgKey = `${prefix}pages/page-1-picture-2.png`;
    const objects = new Map();
    const manifest = (pictures) => ({
        owner_sub: 'alice-sub',
        report_id: 'rep3',
        manifest_key: `${prefix}manifest.json`,
        html_key: `${prefix}report.html`,
        pages: [{
            page_number: '1',
            processing_mode: 'native_xlsx',
            image_key: '',
            spine_key: `${prefix}pages/page-1.xml`,
            workbook_pictures: pictures,
        }],
    });
    objects.set(`${prefix}manifest.json`, JSON.stringify(manifest([
        { object_id: 'drawing-3', image_key: pictureKey, content_type: 'image/png' },
        { object_id: 'drawing-4', image_key: svgKey, content_type: 'image/svg+xml' },
        { object_id: 'no-key' },
    ])));
    objects.set(pictureKey, 'PNGBYTES');
    objects.set(svgKey, '<svg onload="alert(1)"/>');

    const original = S3Client.prototype.send;
    S3Client.prototype.send = async function send(command) {
        const body = objects.get(command.input.Key);
        if (body === undefined) throw new Error('NoSuchKey');
        return { Body: { transformToString: async () => body, transformToByteArray: async () => Buffer.from(body) } };
    };
    const response = () => ({
        statusCode: 200, headers: {}, body: undefined, headersSent: false,
        status(code) { this.statusCode = code; return this; },
        json(body) { this.body = body; return this; },
        setHeader(key, value) { this.headers[key] = value; },
        send(body) { this.body = body; return this; },
    });
    const picture = 'GET /api/reports/:reportId/pages/:pageNumber/pictures/:pictureIndex/image';
    const get = async (sub, params) => {
        const res = response();
        await routes.get(picture)({ user: { sub }, params: { reportId: 'rep3', pageNumber: '1', ...params } }, res);
        return res;
    };
    try {
        const ok = await get('alice-sub', { pictureIndex: '0' });
        assert.equal(ok.statusCode, 200);
        assert.equal(ok.headers['Content-Type'], 'image/png');
        assert.equal(String(ok.body), 'PNGBYTES');

        const odd = await get('alice-sub', { pictureIndex: '1' });
        assert.equal(odd.statusCode, 200);
        assert.equal(odd.headers['Content-Type'], 'image/png', 'a type outside the image allowlist is never echoed');

        assert.equal((await get('alice-sub', { pictureIndex: '2' })).statusCode, 404, 'an entry without a key has nothing to serve');
        assert.equal((await get('alice-sub', { pictureIndex: '9' })).statusCode, 404, 'a position past the list is not found');
        assert.equal((await get('alice-sub', { pictureIndex: '../1' })).statusCode, 400, 'only a plain number is a position');
        assert.equal((await get('alice-sub', { pictureIndex: '-1' })).statusCode, 400);
        assert.equal((await get('bob-sub', { pictureIndex: '0' })).statusCode, 404, 'another user cannot read the report');
        assert.equal((await get('alice-sub', { pictureIndex: '0', pageNumber: '7' })).statusCode, 404, 'an unknown page is not found');

        objects.set(`${prefix}manifest.json`, JSON.stringify(manifest([{ image_key: 'reports/someone-else/rep3/p.png', content_type: 'image/png' }])));
        assert.equal((await get('alice-sub', { pictureIndex: '0' })).statusCode, 500, 'a picture outside the report is refused');
    } finally {
        S3Client.prototype.send = original;
    }
});


test('the agent timeline is rebuilt from the sessions trace, stored once complete, and then read back', async () => {
    const prefix = `reports/${ownerDir('alice-sub')}/rep4/`;
    const SESSION = 'ws-session-48052e5f-98e4-4984-93f7-7f0872e2c728';
    const TRACE = '6b0dc1cb'.repeat(4);
    const objects = new Map();
    const manifest = (extra = {}) => ({
        owner_sub: 'alice-sub', report_id: 'rep4', manifest_key: `${prefix}manifest.json`, html_key: `${prefix}report.html`,
        download_filename: 'Quarterly-Review_BADGERS_report.html',
        archive_key: `${prefix}report.zip`, archive_download_filename: 'Quarterly-Review_BADGERS_report.zip',
        session_id: SESSION, created_at: '2026-11-30T18:35:32.035927+00:00',
        run_profile: { started_at: '2026-11-30T18:34:57.066323+00:00' },
        pages: [], ...extra,
    });
    objects.set(`${prefix}manifest.json`, JSON.stringify(manifest()));
    objects.set(`${prefix}report.html`, '<main>before <!--BADGERS_AGENT_TRACE--> after</main>');
    objects.set(`${prefix}report.zip`, 'ZIPBYTES');

    const T0 = 1796063696000000000n;
    const span = (name, op, offsetS, durS, extra = {}) => ({
        name, op, startTimeUnixNano: String(T0 + BigInt(Math.round(offsetS * 1e9))), durationNano: String(Math.round(durS * 1e9)), ...extra,
    });
    let spans = [
        span('invoke_agent PDFAnalysisAgent', 'invoke_agent', 0, 10, { in_tokens: '300', out_tokens: '30', model: 'us.anthropic.claude-opus-4-7' }),
        span('chat', 'chat', 0.1, 2, { in_tokens: '100', out_tokens: '10', model: 'us.anthropic.claude-opus-4-7' }),
        span('chat us.anthropic.claude-opus-4-7', 'chat', 0.2, 1.8, { in_tokens: '100', out_tokens: '10', model: 'us.anthropic.claude-opus-4-7' }),
        span('execute_tool xlsx-processor___process_xlsx_tool', 'execute_tool', 2.5, 5, { tool: 'xlsx-processor___process_xlsx_tool' }),
        span('chat', 'chat', 7.6, 2, { in_tokens: '200', out_tokens: '20', model: 'us.anthropic.claude-opus-4-7' }),
    ];
    const asRows = list => list.map(item => Object.entries(item).map(([field, value]) => ({ field, value: String(value) })));
    const queries = [];
    const puts = [];
    const originalS3 = S3Client.prototype.send;
    const originalLogs = CloudWatchLogsClient.prototype.send;
    S3Client.prototype.send = async function send(command) {
        if (command.constructor.name === 'PutObjectCommand') {
            puts.push(command.input);
            objects.set(command.input.Key, command.input.Body);
            return {};
        }
        const body = objects.get(command.input.Key);
        if (body === undefined) throw new Error('NoSuchKey');
        return { Body: { transformToString: async () => body, transformToByteArray: async () => Buffer.from(body) } };
    };
    CloudWatchLogsClient.prototype.send = async function send(command) {
        if (command.constructor.name === 'StartQueryCommand') {
            queries.push(command.input.queryString);
            return { queryId: String(queries.length) };
        }
        const text = queries[Number(command.input.queryId) - 1];
        return {
            status: 'Complete',
            results: text.includes('stats count')
                ? asRows([{ traceId: TRACE, spans: 850, first: T0 - 1000000000n, last: T0 + 12000000000n }])
                : asRows(spans),
        };
    };
    const response = () => ({
        statusCode: 200, headers: {}, body: undefined, headersSent: false,
        status(code) { this.statusCode = code; return this; },
        json(body) { this.body = body; return this; },
        setHeader(key, value) { this.headers[key] = value; },
        send(body) { this.body = body; return this; },
    });
    const get = async (path, sub = 'alice-sub', reportId = 'rep4') => {
        const res = response();
        await routes.get(path)({ user: { sub }, params: { reportId } }, res);
        return res;
    };
    const route = 'GET /api/reports/:reportId/agent-trace';
    try {
        const first = await get(route);
        assert.equal(first.statusCode, 200);
        assert.equal(first.body.available, true);
        assert.equal(first.body.complete, true);
        assert.deepEqual(
            [first.body.totals.model_calls, first.body.totals.tool_calls, first.body.totals.input_tokens, first.body.totals.output_tokens],
            [2, 1, 300, 30],
        );
        assert.equal(queries.length, 2, 'one query for the traces of the session, one for the spans of that trace');
        assert.ok(queries[0].includes(SESSION) && queries[1].includes(TRACE));
        assert.equal(puts.length, 1);
        assert.equal(puts[0].Key, `${prefix}agent-trace.json`, 'stored inside the report folder of the owner');

        const again = await get(route);
        assert.equal(again.body.stored, true, 'read back from the stored copy');
        assert.equal(queries.length, 2, 'a stored trace is not queried again');

        const download = await get('GET /api/reports/:reportId/download');
        assert.ok(String(download.body).includes('Agent timeline') && !String(download.body).includes('BADGERS_AGENT_TRACE'));
        assert.ok(String(download.body).includes('before ') && String(download.body).includes(' after'));
        assert.equal(download.headers['Content-Disposition'], 'attachment; filename="Quarterly-Review_BADGERS_report.html"');

        const archive = await get('GET /api/reports/:reportId/download.zip');
        assert.equal(String(archive.body), 'ZIPBYTES');
        assert.equal(archive.headers['Content-Type'], 'application/zip');
        assert.equal(archive.headers['Content-Disposition'], 'attachment; filename="Quarterly-Review_BADGERS_report.zip"');

        assert.equal((await get(route, 'bob-sub')).statusCode, 404, 'another user cannot reach the report or its trace');

        // A trace still arriving (the agent span reports more tokens than the turns seen) is not stored.
        objects.delete(`${prefix}agent-trace.json`);
        puts.length = 0;
        spans = spans.slice(0, 4);
        const partialReport = await get(route);
        assert.equal(partialReport.body.available, true);
        assert.equal(partialReport.body.complete, false);
        assert.equal(puts.length, 0, 'an incomplete trace is never stored');

        // The session id is only ever taken from the owner's manifest and must look like one.
        const hostilePrefix = `reports/${ownerDir('alice-sub')}/rep5/`;
        objects.set(`${hostilePrefix}manifest.json`, JSON.stringify({
            ...manifest({ session_id: 'x" | stats count(*) #' }), report_id: 'rep5',
            manifest_key: `${hostilePrefix}manifest.json`, html_key: `${hostilePrefix}report.html`,
            archive_key: `${hostilePrefix}report.zip`,
        }));
        queries.length = 0;
        const hostile = await get(route, 'alice-sub', 'rep5');
        assert.equal(hostile.body.available, false);
        assert.equal(queries.length, 0, 'a session id that is not well formed reaches no query');
    } finally {
        S3Client.prototype.send = originalS3;
        CloudWatchLogsClient.prototype.send = originalLogs;
    }
});


test('requests for the same agent trace share one set of queries, and a stuck query cannot hold a download', async () => {
    const prefix = `reports/${ownerDir('alice-sub')}/rep6/`;
    const SESSION = 'ws-session-aaaaaaaa-0000-0000-0000-000000000001';
    const TRACE = 'f'.repeat(32);
    const objects = new Map();
    objects.set(`${prefix}manifest.json`, JSON.stringify({
        owner_sub: 'alice-sub', report_id: 'rep6', manifest_key: `${prefix}manifest.json`, html_key: `${prefix}report.html`,
        session_id: SESSION, created_at: '2026-11-30T18:35:32+00:00', run_profile: { started_at: '2026-11-30T18:34:57+00:00' }, pages: [],
    }));
    objects.set(`${prefix}report.html`, '<main>before <!--BADGERS_AGENT_TRACE--> after</main>');
    const T0 = 1796063696000000000n;
    const spans = [
        { name: 'invoke_agent X', op: 'invoke_agent', startTimeUnixNano: String(T0), durationNano: '5000000000', in_tokens: '10', out_tokens: '1', model: 'm' },
        { name: 'chat', op: 'chat', startTimeUnixNano: String(T0 + 100000000n), durationNano: '2000000000', in_tokens: '10', out_tokens: '1', model: 'm' },
    ];
    const asRows = list => list.map(item => Object.entries(item).map(([field, value]) => ({ field, value: String(value) })));
    const queries = [];
    const puts = [];
    let hold = true;
    process.env.AGENT_TRACE_DOWNLOAD_WAIT_MS = '150';
    const originalS3 = S3Client.prototype.send;
    const originalLogs = CloudWatchLogsClient.prototype.send;
    S3Client.prototype.send = async function send(command) {
        if (command.constructor.name === 'PutObjectCommand') {
            puts.push(command.input);
            objects.set(command.input.Key, command.input.Body);
            return {};
        }
        const body = objects.get(command.input.Key);
        if (body === undefined) throw new Error('NoSuchKey');
        return { Body: { transformToString: async () => body, transformToByteArray: async () => Buffer.from(body) } };
    };
    CloudWatchLogsClient.prototype.send = async function send(command) {
        if (command.constructor.name === 'StartQueryCommand') {
            queries.push(command.input.queryString);
            return { queryId: String(queries.length) };
        }
        if (hold) return { status: 'Running' };
        const text = queries[Number(command.input.queryId) - 1];
        return {
            status: 'Complete',
            results: text.includes('stats count')
                ? asRows([{ traceId: TRACE, spans: 2, first: T0 - 1000000000n, last: T0 + 6000000000n }])
                : asRows(spans),
        };
    };
    const response = () => ({
        statusCode: 200, headers: {}, body: undefined, headersSent: false,
        status(code) { this.statusCode = code; return this; },
        json(body) { this.body = body; return this; },
        setHeader(key, value) { this.headers[key] = value; },
        send(body) { this.body = body; return this; },
    });
    const get = async path => {
        const res = response();
        await routes.get(path)({ user: { sub: 'alice-sub' }, params: { reportId: 'rep6' } }, res);
        return res;
    };
    try {
        const viewer = get('GET /api/reports/:reportId/agent-trace');          // the card asks, and waits
        const started = Date.now();
        const download = await get('GET /api/reports/:reportId/download');     // a download asks while that is running
        assert.ok(Date.now() - started < 3000, 'the download gave up waiting at its ceiling');
        assert.ok(String(download.body).includes('took too long'), 'and said why');
        assert.ok(String(download.body).includes('before ') && String(download.body).includes(' after'), 'the rest of the report is intact');
        assert.equal(queries.length, 1, 'the download joined the query already running');

        hold = false;                                                           // the trace arrives
        const finished = await viewer;
        assert.equal(finished.body.complete, true);
        assert.equal(queries.length, 2, 'one query for the traces, one for the spans, for both callers');
        assert.equal(puts.length, 1, 'stored once, so the next request is instant');
        const next = await get('GET /api/reports/:reportId/agent-trace');
        assert.equal(next.body.stored, true);
        assert.equal(queries.length, 2);
    } finally {
        hold = false;
        delete process.env.AGENT_TRACE_DOWNLOAD_WAIT_MS;
        S3Client.prototype.send = originalS3;
        CloudWatchLogsClient.prototype.send = originalLogs;
    }
});

test('the per-turn tool selection is absent, a cleaned list, or rejected', () => {
    assert.equal(parseEnabledTools(undefined), null);
    assert.equal(parseEnabledTools(null), null);
    assert.deepEqual(parseEnabledTools(['full-text', 'table', 'full-text']), ['full-text', 'table']);
    // An agent with no tools cannot run, so an empty selection is refused.
    assert.equal(parseEnabledTools([]), false);
    assert.equal(parseEnabledTools('full-text'), false);
    assert.equal(parseEnabledTools({ 0: 'full-text' }), false);
    assert.equal(parseEnabledTools(['full-text', 3]), false);
    assert.equal(parseEnabledTools(['bad name']), false);
    assert.equal(parseEnabledTools(['a/b']), false);
    assert.equal(parseEnabledTools(Array.from({ length: 201 }, (_, i) => `t${i}`)), false);
});

test('a chat turn id is a UUID and its fingerprint binds the normalized request', () => {
    const turn = '123e4567-e89b-42d3-a456-426614174000';
    assert.equal(parseTurnId(turn.toUpperCase()), turn);
    assert.equal(parseTurnId('not-a-turn'), null);
    const request = { message: 'analyze', sessionId: 'sess-1', docId: 'doc-1', auditMode: false, dynamicTokens: false, enabledTools: ['table'] };
    assert.equal(chatRequestFingerprint(request), chatRequestFingerprint({ ...request }));
    assert.notEqual(chatRequestFingerprint(request), chatRequestFingerprint({ ...request, enabledTools: ['elements'] }));
});

test('a duplicate chat turn returns its ledger status without opening another runtime', async () => {
    const originalDdb = DynamoDBDocumentClient.prototype.send;
    const turnId = '123e4567-e89b-42d3-a456-426614174000';
    const body = { message: 'analyze', session_id: 'sess-1', turn_id: turnId, enabled_tools: ['table'] };
    const requestHash = chatRequestFingerprint({ message: body.message, sessionId: body.session_id, docId: '', auditMode: undefined, dynamicTokens: undefined, enabledTools: body.enabled_tools });
    DynamoDBDocumentClient.prototype.send = async function send(command) {
        assert.equal(command.input.TableName, 'test-chat-turns');
        if (command.input.ConditionExpression) {
            const error = new Error('duplicate');
            error.name = 'ConditionalCheckFailedException';
            throw error;
        }
        return { Item: { request_hash: requestHash, job_id: 'job-1', status: 'RUNNING' } };
    };
    try {
        const duplicate = await invoke('POST /api/chat', { user: { sub: 'alice-sub' }, body });
        assert.equal(duplicate.statusCode, 409);
        assert.deepEqual(duplicate.body, {
            error: 'This turn already started; use its existing job status instead of retrying.',
            turn_id: turnId,
            job_id: 'job-1',
            status: 'RUNNING',
        });
        const changed = await invoke('POST /api/chat', { user: { sub: 'alice-sub' }, body: { ...body, message: 'different' } });
        assert.equal(changed.statusCode, 409);
        assert.equal(changed.body.error, 'turn_id was already used for a different request');
    } finally {
        DynamoDBDocumentClient.prototype.send = originalDdb;
    }
});

test('chat refuses a malformed tool selection before it opens a stream', async () => {
    const res = await invoke('POST /api/chat', {
        user: { sub: 'alice-sub' },
        body: { message: 'hi', session_id: 'sess-1', turn_id: '123e4567-e89b-42d3-a456-426614174000', enabled_tools: [] },
    });
    assert.equal(res.statusCode, 400);
    assert.equal(res.body.error, 'Invalid enabled_tools');
});
