import { randomUUID, createHash } from 'crypto';
import { constants, readFileSync, existsSync, lstatSync, mkdirSync, realpathSync } from 'fs';
import { readFile, readdir, appendFile, writeFile } from 'fs/promises';
import { basename, resolve } from 'path';
import WebSocket from 'ws';
import { SignatureV4 } from '@smithy/signature-v4';
import { HttpRequest } from '@smithy/protocol-http';
import { Sha256 } from '@aws-crypto/sha256-js';
import { fromNodeProviderChain } from '@aws-sdk/credential-providers';
import { BedrockAgentCoreControlClient, ListGatewayTargetsCommand } from '@aws-sdk/client-bedrock-agentcore-control';
import { S3Client, PutObjectCommand, GetObjectCommand, ListObjectsV2Command, DeleteObjectsCommand } from '@aws-sdk/client-s3';
import { CloudWatchLogsClient, StartQueryCommand, GetQueryResultsCommand } from '@aws-sdk/client-cloudwatch-logs';
import { DynamoDBClient } from '@aws-sdk/client-dynamodb';
import { DynamoDBDocumentClient, QueryCommand, DeleteCommand, GetCommand, PutCommand, UpdateCommand } from '@aws-sdk/lib-dynamodb';
import multer from 'multer';
import { listModels, listModelPrices } from './models.js';
import { isInside } from '../pathSafety.js';
import { loadAgentTrace, injectAgentTrace } from '../agentTrace.js';

// Validate the per-turn tool selection sent by the chat UI. Gateway target names are
// hyphenated alphanumerics. Returns null when absent (no override), false when
// malformed or empty (an agent with no tools cannot run), else the cleaned list.
export function parseEnabledTools(raw) {
    if (raw === undefined || raw === null) return null;
    if (!Array.isArray(raw) || raw.length === 0 || raw.length > 200) return false;
    const cleaned = [];
    for (const item of raw) {
        if (typeof item !== 'string' || !/^[a-zA-Z0-9][a-zA-Z0-9-]{0,127}$/.test(item)) return false;
        if (!cleaned.includes(item)) cleaned.push(item);
    }
    return cleaned;
}

const TURN_ID = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

export function parseTurnId(raw) {
    return typeof raw === 'string' && TURN_ID.test(raw) ? raw.toLowerCase() : null;
}

export function chatRequestFingerprint({ message, sessionId, docId, auditMode, dynamicTokens, enabledTools }) {
    return createHash('sha256').update(JSON.stringify({
        message: String(message || ''), session_id: sessionId, doc_id: docId,
        audit_mode: Boolean(auditMode), dynamic_tokens: Boolean(dynamicTokens), enabled_tools: enabledTools || null,
    })).digest('hex');
}

export function mountCoreRoutes(app, PROJECT_ROOT) {
    const DEPLOY_DIR = resolve(PROJECT_ROOT, 'deployment');
    const CONFIG_DIR = resolve(PROJECT_ROOT, 'ui', 'config');
    // ui/.env is the single local-dev env file (written by
    // deployment/scripts/generate_ui_env.sh). index.js has already merged it into
    // process.env; this second read only fills keys the shell left unset.
    const ENV_FILE = resolve(PROJECT_ROOT, 'ui', '.env');
    // In the container the server is copied to /app/server (no `ui/` prefix),
    // so PROJECT_ROOT resolves to `/` and the default ui/logs path lands on the
    // read-only filesystem root, crashing /api/chat with EACCES on mkdir. Allow
    // an explicit override (set in the Dockerfile/ECS task to a writable path)
    // and fall back to the local repo layout for development.
    const LOGS_DIR = process.env.CHAT_LOGS_DIR
        ? resolve(process.env.CHAT_LOGS_DIR)
        : resolve(PROJECT_ROOT, 'ui', 'logs', 'chat_sessions');

    // ── Load env config ──

    function loadEnvFile() {
        const envPath = ENV_FILE;
        if (!existsSync(envPath)) return {};
        const env = {};
        for (const line of readFileSync(envPath, 'utf-8').split('\n')) {
            const m = line.match(/^([A-Z0-9_]+)=(.*)$/);
            if (m) env[m[1]] = m[2].replace(/^["']|["']$/g, '');
        }
        return env;
    }

    // process.env wins over the local .env file. In production the ECS task
    // injects every value from SSM Parameter Store into process.env, so nothing
    // is read from disk; the .env file is a local-development convenience only.
    const ENV = new Proxy(
        { ...loadEnvFile() },
        {
            get(fileEnv, key) {
                const fromProcess = process.env[key];
                if (fromProcess !== undefined && fromProcess !== '') return fromProcess;
                return fileEnv[key];
            },
        }
    );

    // Branding is no longer served here. It is build-time config bundled by the
    // badgers-branding plugin in ui/vite.config.js and imported directly by App.jsx.

    const REGION = ENV.AWS_REGION || process.env.AWS_REGION || 'us-west-2';
    const RUNTIME_ARN = ENV.AGENTCORE_RUNTIME_WEBSOCKET_ARN || '';
    const GATEWAY_ID = ENV.AGENTCORE_GATEWAY_ID || '';
    const AWS_PROFILE = ENV.AWS_PROFILE || process.env.AWS_PROFILE || undefined;

    const credentials = fromNodeProviderChain({ profile: AWS_PROFILE });
    const controlClient = new BedrockAgentCoreControlClient({ region: REGION, credentials });

    const UPLOAD_BUCKET = ENV.S3_UPLOAD_BUCKET || '';
    const OUTPUT_BUCKET = ENV.S3_OUTPUT_BUCKET || '';
    const CONFIG_BUCKET = ENV.S3_CONFIG_BUCKET || '';
    const WS_TIMEOUT_MIN = parseInt(ENV.WS_TIMEOUT_MINUTES, 10) || 30;
    // Resolved per request, not captured at mount time: routes are mounted before
    // index.js awaits loadSSMConfig(), so a value that only arrives from SSM would
    // otherwise be missed.
    const jobsTable = () => ENV.JOBS_TABLE_NAME || '';
    const s3Client = new S3Client({ region: REGION, credentials });
    const cwLogsClient = new CloudWatchLogsClient({ region: REGION, credentials });
    const ddbClient = DynamoDBDocumentClient.from(new DynamoDBClient({ region: REGION, credentials }));
    const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 50 * 1024 * 1024 } });

    const turnLedgerTable = () => ENV.CHAT_TURN_LEDGER_TABLE_NAME || '';
    const turnLedgerKey = (user, turnId) => `turn#${createHash('sha256').update(String(user?.sub || 'local')).digest('hex').slice(0, 24)}#${turnId}`;
    async function claimChatTurn(user, turnId, requestHash, sessionId) {
        const table = turnLedgerTable();
        if (!table) throw new Error('CHAT_TURN_LEDGER_TABLE_NAME not configured');
        const key = turnLedgerKey(user, turnId);
        try {
            await ddbClient.send(new PutCommand({ TableName: table, Item: {
                turn_key: key, record_type: 'chat_turn', turn_id: turnId,
                request_hash: requestHash, session_id: sessionId, status: 'STARTED', started_at: new Date().toISOString(),
                ttl: Math.floor(Date.now() / 1000) + 86400,
            }, ConditionExpression: 'attribute_not_exists(turn_key)' }));
            return { claimed: true, key };
        } catch (error) {
            if (error.name !== 'ConditionalCheckFailedException') throw error;
            const existing = await ddbClient.send(new GetCommand({ TableName: table, Key: { turn_key: key } }));
            return { claimed: false, key, existing: existing.Item || {} };
        }
    }
    async function updateChatTurn(key, fields) {
        const table = turnLedgerTable();
        if (!table || !key) return;
        const names = {}; const values = {}; const sets = [];
        for (const [field, value] of Object.entries(fields)) { names[`#${field}`] = field; values[`:${field}`] = value; sets.push(`#${field} = :${field}`); }
        try { await ddbClient.send(new UpdateCommand({ TableName: table, Key: { turn_key: key }, UpdateExpression: `SET ${sets.join(', ')}`, ExpressionAttributeNames: names, ExpressionAttributeValues: values, ConditionExpression: 'attribute_exists(turn_key)' })); } catch { }
    }

    console.log(`Region: ${REGION}`);
    console.log(`Profile: ${AWS_PROFILE || 'default'}`);
    console.log(`Runtime ARN: ${RUNTIME_ARN ? '✅' : '❌ not set'}`);
    console.log(`Gateway ID: ${GATEWAY_ID || '❌ not set'}`);
    console.log(`Upload Bucket: ${UPLOAD_BUCKET || '❌ not set'}`);

    // ── SigV4 Presigned WebSocket URL ──

    async function getPresignedWsUrl(sessionId) {
        const host = `bedrock-agentcore.${REGION}.amazonaws.com`;
        const encodedArn = encodeURIComponent(RUNTIME_ARN);
        const path = `/runtimes/${encodedArn}/ws`;
        const request = new HttpRequest({
            method: 'GET', protocol: 'wss:', hostname: host, path,
            query: { 'X-Amzn-Bedrock-AgentCore-Runtime-Session-Id': sessionId },
            headers: { host },
        });
        const signer = new SignatureV4({ credentials, region: REGION, service: 'bedrock-agentcore', sha256: Sha256 });
        const signed = await signer.presign(request, { expiresIn: 300 });
        const qs = Object.entries(signed.query).map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`).join('&');
        return `wss://${host}${path}?${qs}`;
    }

    // ── Helpers ──

    async function cwQuery(query, startTime, endTime, limit = 10000, isCancelled = () => false) {
        const { queryId } = await cwLogsClient.send(new StartQueryCommand({
            logGroupName: 'aws/spans',
            startTime: Math.floor(startTime / 1000),
            endTime: Math.floor(endTime / 1000),
            queryString: query, limit,
        }));
        for (let i = 0; i < 60; i++) {
            if (isCancelled()) return [];
            await new Promise(r => setTimeout(r, 1000));
            const result = await cwLogsClient.send(new GetQueryResultsCommand({ queryId }));
            if (['Complete', 'Failed', 'Cancelled', 'Timeout'].includes(result.status)) return result.results || [];
        }
        return [];
    }

    async function s3GetJson(bucket, key) {
        const resp = await s3Client.send(new GetObjectCommand({ Bucket: bucket, Key: key }));
        return JSON.parse(await resp.Body.transformToString());
    }

    function reportOwnerKey(user) {
        if (!user?.sub || user.sub === 'local') return 'local';
        return createHash('sha256').update(user.sub).digest('hex').slice(0, 24);
    }

    function chatLogDir(user, { create = false } = {}) {
        // Authentication is enforced before this router, but the caller identity
        // remains the authorization boundary for the shared service filesystem.
        if (!user?.sub) return null;

        if (create) mkdirSync(LOGS_DIR, { recursive: true });
        if (!existsSync(LOGS_DIR)) return null;

        const logsDirReal = realpathSync(LOGS_DIR);
        const ownerDir = resolve(logsDirReal, reportOwnerKey(user));
        if (!isInside(logsDirReal, ownerDir)) {
            throw Object.assign(new Error('Forbidden'), { status: 403 });
        }

        if (create) mkdirSync(ownerDir, { recursive: true, mode: 0o700 });
        if (!existsSync(ownerDir)) return null;

        // Resolve after creation too, so a symlink in the logs root cannot make
        // a request read or append outside its caller-scoped directory.
        const ownerDirReal = realpathSync(ownerDir);
        if (ownerDirReal !== ownerDir) {
            throw Object.assign(new Error('Forbidden'), { status: 403 });
        }
        return ownerDirReal;
    }

    function transcriptPath(ownerDir, sessionId) {
        const path = resolve(ownerDir, basename(sessionId) + '.log');
        const entry = lstatSync(path, { throwIfNoEntry: false });
        if (!isInside(ownerDir, path) || (entry && !entry.isFile())) {
            throw Object.assign(new Error('Forbidden'), { status: 403 });
        }
        return path;
    }

    function validChatSessionId(value) {
        return typeof value === 'string' && value.length > 0 && !/[^A-Za-z0-9_-]/.test(value);
    }

    function validSessionId(value) {
        return validChatSessionId(value) && value.length <= 128;
    }

    async function callerOwnedEvaluationJobs(user) {
        const table = jobsTable();
        const ownerSub = user?.sub;
        if (!table || !ownerSub) return new Map();

        const candidates = new Map();
        try {
            let key;
            do {
                const page = await ddbClient.send(new QueryCommand({
                    TableName: table,
                    IndexName: 'owner-index',
                    KeyConditionExpression: 'owner_sub = :owner',
                    FilterExpression: 'subtask_id = :orchestrator AND attribute_exists(session_id)',
                    ProjectionExpression: 'job_id, session_id',
                    ExpressionAttributeValues: {
                        ':owner': ownerSub,
                        ':orchestrator': 'orchestrator',
                    },
                    ExclusiveStartKey: key,
                }));
                for (const item of page.Items || []) {
                    if (validSessionId(item.session_id) && item.job_id) {
                        candidates.set(item.job_id, item.session_id);
                    }
                }
                key = page.LastEvaluatedKey;
            } while (key);
        } catch {
            // A session without a durable owner record is deliberately invisible.
            return new Map();
        }

        const jobsBySession = new Map();
        for (const [jobId, sessionId] of candidates) {
            try {
                const records = await loadJobRecords(table, jobId);
                const job = records.find(item => item.subtask_id === 'orchestrator');
                // The GSI finds candidates; the base-table owner row is still
                // authoritative. Re-check the session too, so a stale or malformed
                // index entry cannot attach a result to a different session.
                if (!callerOwnsJob(records, user) || job?.session_id !== sessionId) continue;
                const jobs = jobsBySession.get(sessionId) || [];
                jobs.push(records);
                jobsBySession.set(sessionId, jobs);
            } catch {
                // Omit unreadable job records rather than falling back to bucket
                // enumeration or a caller-supplied S3 key.
            }
        }
        return jobsBySession;
    }

    const EVALUATION_TEXT_EXTENSIONS = new Set(["xml", "json", "html", "htm", "txt"]);

    function outputKeyFromUri(uri) {
        const bucketUri = `s3://${OUTPUT_BUCKET}/`;
        if (typeof uri !== 'string' || !uri.startsWith(bucketUri)) return '';
        const key = uri.slice(bucketUri.length);
        if (!key || key.endsWith('/') || key.includes('..')) return '';
        // Evaluator output is a specialist artifact, never a report, document
        // package, or another user's rating record. Keep those namespaces out of
        // this route even if a bad job row were ever recorded.
        if (key.startsWith('reports/') || key.startsWith('documents/') || key.startsWith('evaluations/')) return '';
        return key;
    }

    function evaluationPageNumber(subtaskId) {
        const value = String(subtaskId || "");
        const match = value.match(/(?:^|[^a-z0-9])page[_-]?0*(\d+)(?:[^0-9]|$)/i)
            || value.match(/#0*(\d+)(?:$|[^0-9])/);
        return match ? String(Number(match[1])) : "";
    }

    function evaluationSessionResults(jobRecords) {
        const results = [];
        const seen = new Set();
        for (const records of jobRecords) {
            for (const item of records) {
                const key = outputKeyFromUri(item.result_s3_key);
                const extension = key.split(".").pop().toLowerCase();
                if (!key || !EVALUATION_TEXT_EXTENSIONS.has(extension) || seen.has(key)) continue;
                seen.add(key);
                const parts = key.split('/');
                const filename = parts[parts.length - 1];
                const specialistIndex = parts.lastIndexOf('specialists');
                const specialist = specialistIndex >= 0
                    ? parts[specialistIndex + 1]
                    : (parts.length >= 3 ? parts[1] : filename.split('_')[0] + '_specialist');
                results.push({
                    key,
                    artifact_id: createHash("sha256").update(key).digest("hex").slice(0, 24),
                    filename,
                    specialist,
                    page_number: evaluationPageNumber(item.subtask_id),
                    output_type: extension,
                });
            }
        }

        return results
            .sort((left, right) => left.key.localeCompare(right.key))
            .map((result, result_index) => ({ ...result, result_index }));
    }

    function publicEvaluationResults(results) {
        // The browser receives a position, not an S3 key. A subsequent result
        // or rating request re-enumerates this caller-authorized session and
        // resolves that position server-side, preventing arbitrary bucket
        // reads/writes.
        return results.map(({ key, ...result }) => result);
    }

    function evaluationRunSummary(results) {
        return {
            artifact_count: results.length,
            specialist_count: new Set(results.map(result => result.specialist)).size,
            page_count: new Set(results.map(result => result.page_number).filter(Boolean)).size,
        };
    }

    const MAX_RATING_RESPONSES_BYTES = 64 * 1024;

    function evaluationRatingsKey(user, sessionId) {
        return `evaluations/${reportOwnerKey(user)}/${sessionId}/session_evaluation.json`;
    }

    function validReportId(value) {
        return typeof value === 'string' && /^[A-Za-z0-9._-]{1,80}$/.test(value);
    }

    // The report index deliberately contains no S3 key. It can still offer a useful
    // catalog label by deriving a filename and human-readable file type from the
    // report title that the finalizer recorded. This is display metadata only; the
    // detail routes remain the source of truth for a report and its page evidence.
    function reportDocumentMetadata(title, reportId) {
        const documentName = String(title || reportId || 'Untitled document')
            .split(/[\\/]/)
            .pop()
            .slice(0, 512) || 'Untitled document';
        const extension = documentName.includes('.')
            ? documentName.slice(documentName.lastIndexOf('.') + 1).toLowerCase()
            : '';
        const documentTypes = {
            pdf: 'PDF',
            docx: 'Word document',
            pptx: 'Presentation',
            xlsx: 'Workbook',
            png: 'Image',
            jpg: 'Image',
            jpeg: 'Image',
            tif: 'Image',
            tiff: 'Image',
            webp: 'Image',
            gif: 'Image',
        };
        return {
            document_name: documentName,
            document_type: documentTypes[extension] || 'Document',
        };
    }

    function reportDownloadFilename(manifest) {
        // The manifest is an artifact, not a trusted HTTP-header value. Keep the
        // browser filename useful while allowing neither path separators nor
        // header-breaking characters to reach Content-Disposition.
        const raw = typeof manifest?.download_filename === 'string' ? manifest.download_filename : '';
        const cleaned = raw.replace(/[^A-Za-z0-9._-]+/g, '-').replace(/^[._-]+|[._-]+$/g, '').slice(0, 128);
        return cleaned.endsWith('.html') ? cleaned : `${cleaned || manifest.report_id}.html`;
    }

    function reportArchiveFilename(manifest) {
        const raw = typeof manifest?.archive_download_filename === 'string' ? manifest.archive_download_filename : '';
        const cleaned = raw.replace(/[^A-Za-z0-9._-]+/g, '-').replace(/^[._-]+|[._-]+$/g, '').slice(0, 128);
        return cleaned.endsWith('.zip') ? cleaned : `${cleaned || manifest.report_id}.zip`;
    }

    async function loadReportManifest(req, reportId) {
        if (!OUTPUT_BUCKET) throw Object.assign(new Error('S3_OUTPUT_BUCKET not configured'), { status: 503 });
        if (!validReportId(reportId)) throw Object.assign(new Error('Invalid report id'), { status: 400 });
        const ownerKey = reportOwnerKey(req.user);
        const prefix = `reports/${ownerKey}/${reportId}/`;
        const manifestKey = `${prefix}manifest.json`;
        let manifest;
        try {
            manifest = await s3GetJson(OUTPUT_BUCKET, manifestKey);
        } catch {
            throw Object.assign(new Error('Report not found'), { status: 404 });
        }
        if (manifest.owner_sub !== req.user.sub || manifest.report_id !== reportId) {
            throw Object.assign(new Error('Report not found'), { status: 404 });
        }
        const declaredKeys = [manifest.manifest_key, manifest.html_key];
        if (manifest.archive_key) declaredKeys.push(manifest.archive_key);
        for (const page of manifest.pages || []) {
            declaredKeys.push(page.spine_key);
            // A page built from a native document (PDF, DOCX, XLSX) has no page image,
            // and the report builder records that as an empty image_key. Only an image
            // that is named has to stay inside the report's prefix.
            if (page.image_key) declaredKeys.push(page.image_key);
            // Optional and absent from reports generated before it existed, so it is
            // only confined when present — pushing undefined would fail the manifest
            // outright on every older report.
            if (page.enhanced_image_key) declaredKeys.push(page.enhanced_image_key);
            for (const picture of page.workbook_pictures || []) {
                if (picture.image_key) declaredKeys.push(picture.image_key);
            }
            for (const inspection of page.inspections || []) {
                if (inspection.crop_image_key) declaredKeys.push(inspection.crop_image_key);
            }
            // The report's copy of each specialist's result. Optional: reports built
            // before specialist outputs were copied have none.
            for (const specialist of page.specialists || []) {
                if (specialist && specialist.output_key) declaredKeys.push(specialist.output_key);
            }
        }
        if (declaredKeys.some(key => typeof key !== 'string' || !key.startsWith(prefix))) {
            throw Object.assign(new Error('Invalid report manifest'), { status: 500 });
        }
        return { manifest, prefix };
    }

    async function sendReportObject(res, key, contentType, filename = '', transform = null) {
        const object = await s3Client.send(new GetObjectCommand({ Bucket: OUTPUT_BUCKET, Key: key }));
        let bytes = Buffer.from(await object.Body.transformToByteArray());
        if (transform) bytes = Buffer.from(transform(bytes.toString('utf8')), 'utf8');
        res.setHeader('Content-Type', contentType);
        res.setHeader('X-Content-Type-Options', 'nosniff');
        res.setHeader('Cache-Control', 'private, max-age=300');
        if (filename) res.setHeader('Content-Disposition', `attachment; filename="${filename}"`);
        res.send(bytes);
    }

    // ── Routes ──

    // The load balancer's health_check_path (deployment/stacks/ecs_stack.py) and the only
    // unauthenticated route under /api/, because the balancer carries no Cognito token.
    // Named for what it is; it was /api/env, which invited config to accumulate on it.
    //
    // Discloses nothing. It previously returned the region, gateway id and both bucket
    // names to any caller: the service defaults to public subnets and therefore an
    // internet-facing load balancer (UI_PUBLIC_ACCESS in deployment/app.py), so that
    // response was public. Bucket names occupy a global namespace and the deployment id
    // embedded in them derives every other resource name in the deployment.
    //
    // Keep this a constant. Anything added here is served to anonymous callers.
    app.get('/api/healthcheck', (_req, res) => {
        res.json({ status: 'ok' });
    });

    // No deployment-config route here by design. The Home "Environment" panel that used
    // to display the region, gateway id and bucket names is gone: every field was
    // rendered as text and none was used by the browser, which never talks to S3,
    // DynamoDB or AgentCore directly — the server does, with the task role. Even the
    // region identifies the deployment, so nothing is sent.
    //
    // Note /api/config is reserved by an admin guidance route (routes/admin.js).
    // Per-deployment tags are changed only through the local configuration planner.

    // ── Tools ──

    app.get('/api/tools', async (_req, res) => {
        if (!GATEWAY_ID) return res.json({ tools: [], error: 'AGENTCORE_GATEWAY_ID not set' });
        try {
            const allTargets = [];
            let nextToken;
            do {
                const cmd = new ListGatewayTargetsCommand({ gatewayIdentifier: GATEWAY_ID, ...(nextToken && { nextToken }) });
                const result = await controlClient.send(cmd);
                allTargets.push(...(result.items || []));
                nextToken = result.nextToken;
            } while (nextToken);
            const tools = allTargets.map(t => t.name).sort();
            res.json({ tools });
        } catch (e) {
            res.json({ tools: [], error: e.message });
        }
    });

    // ── File Upload (S3) ──

    app.post('/api/upload', upload.single('file'), async (req, res) => {
        if (!req.file) return res.status(400).json({ error: 'No file provided' });
        if (!UPLOAD_BUCKET) return res.status(500).json({ error: 'S3_UPLOAD_BUCKET not configured' });
        // The extension selects the intake contract. Magic bytes only validate
        // that the upload is coherent with that contract; content inspection is
        // repeated by the selected processor before it extracts anything.
        const buf = req.file.buffer;
        const filename = req.file.originalname.replace(/[^a-zA-Z0-9._-]/g, '_');
        const extension = filename.slice(filename.lastIndexOf('.')).toLowerCase();
        const hex = (n) => buf.slice(0, n).toString('hex');
        const ascii = (a, b) => buf.slice(a, b).toString('latin1');
        const isPdf = buf.length >= 5 && ascii(0, 5) === '%PDF-';
        const isZip = buf.length >= 4 && ascii(0, 4) === 'PK\u0003\u0004';
        const isPng = buf.length >= 8 && hex(8) === '89504e470d0a1a0a'; // pragma: allowlist secret -- PNG file signature
        const isJpeg = buf.length >= 3 && hex(3) === 'ffd8ff';
        const isGif = buf.length >= 6 && (ascii(0, 6) === 'GIF87a' || ascii(0, 6) === 'GIF89a');
        const isWebp = buf.length >= 12 && ascii(0, 4) === 'RIFF' && ascii(8, 12) === 'WEBP';
        const isTiff = buf.length >= 4 && (hex(4) === '49492a00' || hex(4) === '4d4d002a');
        const isImage = isPng || isJpeg || isGif || isWebp || isTiff;
        const imageExtensions = new Set(['.png', '.jpg', '.jpeg', '.tif', '.tiff', '.webp', '.gif']);
        if (extension === '.doc') return res.status(400).json({ error: 'Legacy .doc files are not supported. Save as DOCX or PDF.' });
        if (extension === '.docm') return res.status(400).json({ error: 'Macro-enabled .docm files are not supported.' });
        if (['.xls', '.xlsb', '.xlsm', '.xltm'].includes(extension)) return res.status(400).json({ error: 'Macro-enabled and legacy Excel formats are not supported. Save a macro-free workbook as .xlsx.' });
        if (!['.pdf', '.docx', '.pptx', '.xlsx', ...imageExtensions].includes(extension)) return res.status(400).json({ error: 'Supported extensions: DOCX, PPTX, XLSX, PDF, PNG, JPEG, TIFF, WebP, and GIF' });
        if (extension === '.pdf' && !isPdf) return res.status(400).json({ error: 'The .pdf upload does not contain PDF data' });
        if (extension === '.docx' && !isZip) return res.status(400).json({ error: 'The .docx upload does not contain an OOXML ZIP package' });
        if (extension === '.xlsx' && !isZip) return res.status(400).json({ error: 'The .xlsx upload does not contain an OOXML ZIP package' });
        if (extension === '.pptx' && !isZip) return res.status(400).json({ error: 'The .pptx upload does not contain an OOXML ZIP package' });
        if (imageExtensions.has(extension) && !isImage) return res.status(400).json({ error: 'The image extension does not match the uploaded file data' });
        // Images are sent to the vision models without the PDF flow's per-page
        // recompression, so the raw bytes hit the foundation ImageProcessor's
        // 20MB validation cap. Reject early with a clear message instead of
        // failing mid-pipeline. PDFs keep the 50MB multer limit.
        if (imageExtensions.has(extension) && req.file.size > 20 * 1024 * 1024) return res.status(400).json({ error: 'Image files must be 20MB or smaller' });

        const inputType = extension === '.docx' ? 'docx' : extension === '.pptx' ? 'pptx' : extension === '.xlsx' ? 'xlsx' : extension === '.pdf' ? 'pdf' : 'image';
        const contentType = extension === '.docx'
            ? 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
            : extension === '.pptx'
                ? 'application/vnd.openxmlformats-officedocument.presentationml.presentation'
                : extension === '.xlsx'
                    ? 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
                : req.file.mimetype;
        // doc_id is the top level of the job-tracking hierarchy
        // (doc_id -> job_id -> subtask_id). A fresh UUID per upload, so
        // re-uploading the same file is treated as a new document.
        const docId = randomUUID();
        const s3Key = `uploads/${docId}/${filename}`;
        try {
            await s3Client.send(new PutObjectCommand({
                Bucket: UPLOAD_BUCKET,
                Key: s3Key,
                Body: req.file.buffer,
                ContentType: contentType,
                Metadata: { doc_id: docId, input_type: inputType },
            }));
            res.json({ s3Uri: `s3://${UPLOAD_BUCKET}/${s3Key}`, docId, filename, size: req.file.size, inputType });
        } catch (e) {
            res.status(500).json({ error: e.message });
        }
    });

    // ── Chat warmup ──

    // Called by the chat UI on mount, before the user types. Opening a socket with
    // the chat's session id allocates that session's microVM, and the warmup frame
    // has the agent fetch its token, open the Gateway session, list tools and build
    // the model. Both persist in the microVM, so /api/chat — which opens its own
    // socket on the same session id — finds them ready. Never reaches the model.
    const WARMUP_TIMEOUT_MS = 60000;

    app.post('/api/chat/warmup', async (req, res) => {
        const { session_id } = req.body || {};
        if (!validChatSessionId(session_id)) return res.status(400).json({ error: 'Invalid session_id' });
        if (!RUNTIME_ARN) return res.status(503).json({ error: 'AGENTCORE_RUNTIME_WEBSOCKET_ARN not configured' });

        const started = Date.now();
        let ws;
        let settled = false;
        const settle = (status, body) => {
            if (settled) return;
            settled = true;
            clearTimeout(timer);
            if (ws && ws.readyState === WebSocket.OPEN) ws.close();
            if (!res.headersSent) res.status(status).json({ ...body, total_ms: Date.now() - started });
        };
        const timer = setTimeout(() => settle(504, { error: 'Warmup timed out' }), WARMUP_TIMEOUT_MS);

        try {
            ws = new WebSocket(await getPresignedWsUrl(session_id));
        } catch (e) {
            return settle(502, { error: e.message });
        }
        ws.on('open', () => {
            // Settled while still connecting (timeout or client gone): close() is only
            // safe once open, so it is done here rather than left dangling.
            if (settled) { ws.close(); return; }
            ws.send(JSON.stringify({ warmup: true, session_id }));
        });
        ws.on('message', (raw) => {
            try {
                const str = raw.toString();
                const data = str.startsWith('data: ') ? JSON.parse(str.slice(6)) : JSON.parse(str);
                if (data.type === 'warm') settle(200, { ok: true, tools: data.tools, agent_ms: data.elapsed_ms });
                else if (data.type === 'warm_error') settle(502, { error: data.message || 'Warmup failed' });
            } catch { /* parse error — skip */ }
        });
        ws.on('error', (e) => settle(502, { error: e.message }));
        ws.on('close', () => settle(502, { error: 'Runtime closed the socket before warmup completed' }));
        // The browser left (unmount, New Session) before the agent answered. The
        // agent keeps warming regardless; only the socket is ours to close.
        res.on('close', () => {
            if (settled) return;
            settled = true;
            clearTimeout(timer);
            if (ws && ws.readyState === WebSocket.OPEN) ws.close();
        });
    });

    // ── Chat (WebSocket to AgentCore Runtime, SSE to frontend) ──

    app.post('/api/chat', async (req, res) => {
        const { message, session_id, audit_mode, dynamic_tokens, doc_id: requestDocId } = req.body;
        const turnId = parseTurnId(req.body.turn_id);
        if (!turnId) return res.status(400).json({ error: 'Invalid turn_id' });
        if (!validChatSessionId(session_id)) return res.status(400).json({ error: 'Invalid session_id' });
        // Optional per-turn tool selection: Gateway target names the user left checked.
        // null/absent means "every deployed tool". The runtime ignores names that are
        // not deployed, so only the shape is checked here.
        const enabledTools = parseEnabledTools(req.body.enabled_tools);
        if (enabledTools === false) return res.status(400).json({ error: 'Invalid enabled_tools' });
        // doc_id is a server-minted UUID from /api/upload. Validate rather than
        // trust it: it reaches DynamoDB as a key attribute on the job record.
        if (requestDocId && !/^[a-zA-Z0-9-]{1,64}$/.test(requestDocId)) return res.status(400).json({ error: 'Invalid doc_id' });
        // Attachment content carries the exact upload URI into the user message.
        // Recover its server-minted document ID when the attachment adapter did
        // not copy docId into the chat request, and reject conflicting identities.
        const uploadDocIds = [...String(message || '').matchAll(/s3:\/\/([^/\s]+)\/uploads\/([a-zA-Z0-9-]{1,64})\//g)]
            .filter(match => match[1] === UPLOAD_BUCKET)
            .map(match => match[2]);
        const inferredDocIds = [...new Set(uploadDocIds)];
        if (inferredDocIds.length > 1) return res.status(400).json({ error: 'Message references multiple uploaded documents' });
        const inferredDocId = inferredDocIds[0] || '';
        if (requestDocId && inferredDocId && requestDocId !== inferredDocId) {
            return res.status(400).json({ error: 'doc_id does not match the uploaded document URI' });
        }
        const doc_id = requestDocId || inferredDocId;
        if (!RUNTIME_ARN) return res.status(503).json({ error: 'AGENTCORE_RUNTIME_WEBSOCKET_ARN not configured' });

        // The session ID is a correlation identifier, never an access token.
        // Store it below an opaque caller-specific directory so another
        // authenticated user cannot enumerate or open this transcript.
        let logFile;
        try {
            const ownerLogDir = chatLogDir(req.user, { create: true });
            if (!ownerLogDir) return res.status(403).json({ error: 'Forbidden' });
            logFile = transcriptPath(ownerLogDir, session_id);
        } catch {
            return res.status(403).json({ error: 'Forbidden' });
        }
        const requestHash = chatRequestFingerprint({ message, sessionId: session_id, docId: doc_id, auditMode: audit_mode, dynamicTokens: dynamic_tokens, enabledTools });
        let turn;
        try {
            turn = await claimChatTurn(req.user, turnId, requestHash, session_id);
        } catch (error) {
            // Keep the client response intentionally generic: AWS errors can
            // expose account, table, or policy details. The server log has the
            // error class needed to distinguish a missing SSM value, IAM grant,
            // or DynamoDB availability issue for this correlation ID.
            console.error(
                `[chat] idempotency claim failed session=${session_id} turn=${turnId} error=${error?.name || 'Error'}`
            );
            return res.status(503).json({ error: 'Could not establish idempotency for this turn' });
        }
        if (!turn.claimed) {
            if (turn.existing.request_hash !== requestHash) return res.status(409).json({ error: 'turn_id was already used for a different request' });
            return res.status(409).json({ error: 'This turn already started; use its existing job status instead of retrying.', turn_id: turnId, job_id: turn.existing.job_id || '', status: turn.existing.status || 'STARTED' });
        }

        const chatStarted = Date.now();
        console.log(`${new Date().toISOString()} User chat send session=${session_id}`);
        const logOptions = { flag: constants.O_APPEND | constants.O_CREAT | constants.O_WRONLY | constants.O_NOFOLLOW, mode: 0o600 };
        const log = (line) => { appendFile(logFile, line + '\n', logOptions).catch(() => { }); };
        log(`\n${'='.repeat(60)}`);
        log(`[${new Date().toISOString()}] USER: ${message}`);
        log(`audit_mode=${audit_mode} dynamic_tokens=${dynamic_tokens}`);
        log('-'.repeat(60));

        res.setHeader('Content-Type', 'text/event-stream');
        res.setHeader('Cache-Control', 'no-cache');
        res.setHeader('Connection', 'keep-alive');
        res.flushHeaders();

        const send = (type, text) => {
            res.write(`data: ${JSON.stringify({ type, text })}\n\n`);
            if (type === 'text' || type === 'thinking' || type === 'error') log(`[${type}] ${text}`);
        };

        // An SSE comment line. The client parser ignores anything not starting with
        // "data: ", so the content is irrelevant — the bytes are the point.
        //
        // Two reasons this has to exist. The deployed load balancer closes any
        // connection with no data in EITHER direction for 60s (idle_timeout
        // .timeout_seconds, the AWS default, which CfnExpressGatewayService does not
        // expose), and this stream writes nothing for the whole of a tool call:
        // full_text has taken 115s on a dense page, so a slow specialist dropped the
        // connection every time. AWS's documented remedy is to send at least one byte
        // per idle period.
        //
        // Second, writing is the only way to notice the client has gone. TCP does not
        // report a closed peer until you write to it, so without a heartbeat an
        // abandoned request is discovered only when the next real event arrives — which
        // is how a completed specialist's result was thrown away with no error shown.
        const HEARTBEAT_MS = 15000;
        const heartbeat = setInterval(() => {
            if (res.writableEnded) return;
            res.write(': ping\n\n');
        }, HEARTBEAT_MS);

        try {
            send('status', 'Connecting...');
            const wsUrl = await getPresignedWsUrl(session_id);
            const ws = new WebSocket(wsUrl);
            const wsTimeout = setTimeout(() => {
                if (ws.readyState === WebSocket.OPEN) { send('error', `Request timed out after ${WS_TIMEOUT_MIN} minutes`); ws.close(); }
            }, WS_TIMEOUT_MIN * 60 * 1000);

            let ended = false;
            let sawText = false; let textBlockEnded = false;
            const finish =() => { if (ended) return; ended = true; clearTimeout(wsTimeout); clearInterval(heartbeat); send('done', ''); res.end(); };

            ws.on('open', () => {
                send('status', 'Thinking...');
                ws.send(JSON.stringify({
                    prompt: message,
                    session_id,
                    actor_id: req.user?.sub || 'local',
                    user_name: req.user?.email || 'local',
                    audit_mode: audit_mode || false,
                    dynamic_tokens_enabled: dynamic_tokens || false,
                    doc_id: doc_id || '',
                    turn_id: turnId,
                    ...(enabledTools ? { enabled_tools: enabledTools } : {}),
                    tool_override: enabledTools
                        ? { source: 'chat_ui', mode: 'restricted', enabled_targets: enabledTools }
                        : { source: 'chat_ui', mode: 'all' },
                }));
            });

            ws.on('message', (raw) => {
                try {
                    const str = raw.toString();
                    const data = str.startsWith('data: ') ? JSON.parse(str.slice(6)) : JSON.parse(str);
                    if (data.event && typeof data.event === 'object') {
                        const delta = data.event?.contentBlockDelta?.delta;
                        if (delta?.reasoningContent?.text) { send('thinking', delta.reasoningContent.text); return; }
                        if (delta?.text) {
                            // The first text of a new block after earlier text starts a
                            // new paragraph: consecutive agent turns otherwise run together.
                            send('text', (textBlockEnded ? '\n\n' : '') + delta.text);
                            textBlockEnded = false; sawText = true;
                            return;
                        }
                        if (data.event?.contentBlockStop && sawText) textBlockEnded = true;
                        return;
                    }
                    if (data.reasoningText) return;
                    if ('data' in data && typeof data.data === 'string') return;
                    // The agent emits this once per turn, when it mints a job_id on
                    // the first specialist tool call. Logging it is what makes a
                    // chat session traceable back to its job record.
                    if (data.type === 'job') {
                        updateChatTurn(turn.key, { status: 'RUNNING', job_id: data.job_id, updated_at: new Date().toISOString() });
                        log(`[job] job_id=${data.job_id} doc_id=${data.doc_id || 'none'}`);
                        res.write(`data: ${JSON.stringify({ type: 'job', job_id: data.job_id, doc_id: data.doc_id || '' })}\n\n`);
                        return;
                    }
                    if (data.current_tool_use) { send('status', `Using ${data.current_tool_use.name || 'tool'}`); log(`[tool] ${data.current_tool_use.name || 'unknown'}`); }
                    else if (data.init_event_loop || data.start_event_loop) { send('status', 'Thinking...'); }
                    if (data.complete || data.force_stop || data.type === 'error' || (data.result != null)) {
                        updateChatTurn(turn.key, { status: data.type === 'error' ? 'FAILED' : 'COMPLETE', completed_at: new Date().toISOString() });
                        if (data.type === 'error') send('error', data.message || 'Unknown error');
                        if (!ended) console.log(`${new Date().toISOString()} Assistant final response session=${session_id} ${Date.now() - chatStarted}ms${data.type === 'error' ? ' (error)' : ''}`);
                        log(`[done] ${new Date().toISOString()}`);
                        finish(); ws.close();
                    }
                } catch (e) { /* parse error — skip */ }
            });

            ws.on('error', (e) => {
                if (!ended) updateChatTurn(turn.key, { status: 'FAILED', completed_at: new Date().toISOString() });
                send('error', e.message); finish();
            });
            ws.on('close', () => { finish(); });
            req.on('close', () => {
                clearInterval(heartbeat);
                // Recorded because an abandoned request and a clean finish were
                // previously indistinguishable in the log: both simply stopped. `ended`
                // is set only once the agent reported completion, so reaching here
                // without it means the browser went away mid-run. The runtime keeps
                // the run going without a client (agent/stream_relay.py); only the
                // live stream is lost.
                if (!ended) log(`[client-gone] ${new Date().toISOString()} browser closed the stream before the run finished`);
                if (ws.readyState === WebSocket.OPEN) ws.close();
            });
        } catch (e) {
            clearInterval(heartbeat);
            updateChatTurn(turn.key, { status: 'FAILED', completed_at: new Date().toISOString() });
            send('error', e.message); res.end();
        }
    });

    // ── Reports ──

    // Every report owned by the caller, newest first, via the owner-index GSI.
    //
    // Ownership is asserted from DynamoDB, not inferred from the bucket layout.
    // The job-level row carries owner_sub (foundation/job_state.create_job) and
    // the report pointer (job_state.set_report), so one keyed query returns
    // exactly this caller's reports and nothing else. This replaced a paginated
    // LIST of reports/{ownerKey}/ followed by a GetObject on every manifest found
    // to re-check its owner_sub — a cost linear in the number of reports, on a
    // path scoped by a hashed key segment rather than by the identity itself.
    //
    // The detail routes below still read the manifest, and still re-verify
    // owner_sub against it: this query decides what the caller may enumerate, not
    // what they may open.
    app.get('/api/reports', async (req, res) => {
        const table = jobsTable();
        if (!table) return res.status(503).json({ error: 'JOBS_TABLE_NAME not configured' });
        // No identity, no partition key, no listing. An unauthenticated caller
        // cannot reach a query that would return another user's rows.
        const ownerSub = req.user?.sub;
        if (!ownerSub) return res.status(403).json({ error: 'Forbidden' });
        try {
            const reports = [];
            let key;
            do {
                const page = await ddbClient.send(new QueryCommand({
                    TableName: table,
                    IndexName: 'owner-index',
                    KeyConditionExpression: 'owner_sub = :owner',
                    // Job rows exist from the moment analysis starts; only those
                    // that produced a report belong in this list.
                    FilterExpression: 'attribute_exists(report_id)',
                    ExpressionAttributeValues: { ':owner': ownerSub },
                    ScanIndexForward: false,
                    ExclusiveStartKey: key,
                }));
                for (const item of page.Items || []) {
                    if (!validReportId(item.report_id)) continue;
                    reports.push({
                        report_id: item.report_id,
                        title: item.report_title || item.report_id,
                        ...reportDocumentMetadata(item.report_title, item.report_id),
                        created_at: item.report_created_at || item.started_at,
                        page_count: item.report_page_count ?? 0,
                        doc_id: item.doc_id || '',
                        session_id: item.session_id || '',
                    });
                }
                key = page.LastEvaluatedKey;
            } while (key);
            // The index sorts on started_at, which is when the job began; the list
            // shows when the report was generated. Order by what is displayed.
            reports.sort((a, b) => String(b.created_at).localeCompare(String(a.created_at)));
            res.json({ reports });
        } catch (e) {
            res.status(500).json({ error: e.message });
        }
    });

    // The gallery asks only for page one. The browser never receives an object key:
    // loadReportManifest verifies both the caller and the report namespace before
    // this route reads the declared first-page image. A native-only document can
    // legitimately have no page image, so it responds with 204 and the UI uses a
    // document-type placeholder rather than treating that as a report failure.
    app.get('/api/reports/:reportId/thumbnail', async (req, res) => {
        try {
            const { manifest } = await loadReportManifest(req, req.params.reportId);
            const firstPage = (manifest.pages || [])[0];
            if (!firstPage?.image_key) return res.status(204).end();
            await sendReportObject(res, firstPage.image_key, 'image/jpeg');
        } catch (e) {
            if (!res.headersSent) res.status(e.status || 500).json({ error: e.message });
        }
    });

    app.get('/api/reports/:reportId/manifest', async (req, res) => {
        try {
            const { manifest } = await loadReportManifest(req, req.params.reportId);
            res.json(manifest);
        } catch (e) {
            res.status(e.status || 500).json({ error: e.message });
        }
    });

    // The orchestrating agent's own timeline: each model turn with the tokens Bedrock reported, and
    // each tool call, rebuilt from the spans AgentCore writes to aws/spans. The report is built
    // before the agent's last turn finishes, so this is read when the report is opened. Only the
    // owner's own manifest can name the session, and only a short allowlist of span fields is read.
    const AGENT_TRACE_CACHE_MS = 60 * 1000;
    const agentTraceCache = new Map();
    const agentTraceInflight = new Map();

    // Resolves to `fallback` if the work takes longer than `ms`. The work itself carries on, so a
    // trace that finishes late is still stored for the next request.
    function withTimeout(promise, ms, fallback) {
        let timer;
        return Promise.race([promise, new Promise(resolve => { timer = setTimeout(() => resolve(fallback), ms); })])
            .finally(() => clearTimeout(timer));
    }

    async function agentTraceFor(manifest, prefix) {
        const storedKey = `${prefix}agent-trace.json`;
        let stale = null;
        try {
            const stored = { ...(await s3GetJson(OUTPUT_BUCKET, storedKey)), stored: true };
            // Version 2 covers every message of the job. An older stored trace read one message only, so
            // it is read again; if the trace log no longer has it, the old one is better than nothing.
            if (stored.trace_version >= 2) return stored;
            stale = stored;
        } catch { /* not stored yet */ }
        const cached = agentTraceCache.get(storedKey);
        if (cached && Date.now() - cached.at < AGENT_TRACE_CACHE_MS) return cached.trace;
        // Two requests at once (the viewer's card and a download) share one set of queries.
        if (agentTraceInflight.has(storedKey)) return agentTraceInflight.get(storedKey);
        const work = readAgentTrace(manifest, storedKey)
            .then(trace => (stale && trace.available === false ? { ...stale, partial: true } : trace))
            .finally(() => agentTraceInflight.delete(storedKey));
        agentTraceInflight.set(storedKey, work);
        return work;
    }

    async function readAgentTrace(manifest, storedKey) {
        let trace;
        try {
            // The run starts at its earliest step. A report built before this was fixed recorded the
            // start of the last message's job row instead, which is later than the work.
            const stepStarts = ((manifest.run_profile || {}).steps || []).map(step => Date.parse(step.started_at || '')).filter(Number.isFinite);
            const recordedStart = Date.parse((manifest.run_profile || {}).started_at || '');
            const jobStartMs = Math.min(...stepStarts, ...(Number.isFinite(recordedStart) ? [recordedStart] : []));
            const createdMs = Date.parse(manifest.created_at || '') || Date.now();
            const jobEndMs = Date.parse((manifest.run_profile || {}).completed_at || '') || createdMs;
            trace = await loadAgentTrace(cwQuery, {
                sessionId: String(manifest.session_id || ''),
                windowStartMs: (Number.isFinite(jobStartMs) ? jobStartMs : createdMs) - 15 * 60 * 1000,
                windowEndMs: createdMs + 30 * 60 * 1000,
                jobStartMs,
                jobEndMs,
            });
        } catch (e) {
            console.warn(`[agent-trace] could not read the trace for ${storedKey}: ${e.message}`);
            return { available: false, reason: 'The agent trace could not be read.' };
        }
        if (trace.available && trace.complete) {
            // Complete means the agent's own span is there and its model calls add up to its tokens.
            // Stored once, so the audit trail survives the trace log's retention.
            try {
                await s3Client.send(new PutObjectCommand({
                    Bucket: OUTPUT_BUCKET, Key: storedKey, Body: JSON.stringify(trace),
                    ContentType: 'application/json; charset=utf-8', CacheControl: 'private, max-age=300',
                }));
            } catch (e) {
                console.warn(`[agent-trace] could not store ${storedKey}: ${e.message}`);
            }
        } else {
            agentTraceCache.set(storedKey, { at: Date.now(), trace });
        }
        return trace;
    }

    app.get('/api/reports/:reportId/agent-trace', async (req, res) => {
        try {
            const { manifest, prefix } = await loadReportManifest(req, req.params.reportId);
            res.json(await agentTraceFor(manifest, prefix));
        } catch (e) {
            res.status(e.status || 500).json({ error: e.message });
        }
    });

    app.get('/api/reports/:reportId/pages/:pageNumber/image', async (req, res) => {
        try {
            const { manifest } = await loadReportManifest(req, req.params.reportId);
            const page = (manifest.pages || []).find(item => String(item.page_number) === req.params.pageNumber);
            if (!page) return res.status(404).json({ error: 'Page not found' });
            if (!page.image_key) return res.status(404).json({ error: 'Page has no image' });
            await sendReportObject(res, page.image_key, 'image/jpeg');
        } catch (e) {
            if (!res.headersSent) res.status(e.status || 500).json({ error: e.message });
        }
    });

    // The enhanced copy of the page, when the run enhanced it. 404 rather than an
    // error when absent: a clean page is never enhanced, and reports predating
    // enhanced_image_key have none at all.
    app.get('/api/reports/:reportId/pages/:pageNumber/enhanced-image', async (req, res) => {
        try {
            const { manifest } = await loadReportManifest(req, req.params.reportId);
            const page = (manifest.pages || []).find(item => String(item.page_number) === req.params.pageNumber);
            if (!page) return res.status(404).json({ error: 'Page not found' });
            if (!page.enhanced_image_key) return res.status(404).json({ error: 'Page has no enhanced image' });
            await sendReportObject(res, page.enhanced_image_key, 'image/jpeg');
        } catch (e) {
            if (!res.headersSent) res.status(e.status || 500).json({ error: e.message });
        }
    });

    app.get('/api/reports/:reportId/pages/:pageNumber/inspections/:inspectionIndex/image', async (req, res) => {
        try {
            const { manifest } = await loadReportManifest(req, req.params.reportId);
            const page = (manifest.pages || []).find(item => String(item.page_number) === req.params.pageNumber);
            if (!page) return res.status(404).json({ error: 'Page not found' });
            if (!/^(0|[1-9][0-9]*)$/.test(req.params.inspectionIndex)) {
                return res.status(400).json({ error: 'Invalid inspection index' });
            }
            const inspection = (page.inspections || [])[Number(req.params.inspectionIndex)];
            if (!inspection?.crop_image_key) {
                return res.status(404).json({ error: 'Inspection crop not found' });
            }
            await sendReportObject(res, inspection.crop_image_key, 'image/png');
        } catch (e) {
            if (!res.headersSent) res.status(e.status || 500).json({ error: e.message });
        }
    });

    // A picture Vision analyzed in a workbook, as the report kept it. Like the specialist
    // output below, the caller names a position in the manifest's list, never a key, so only
    // objects the owner's own manifest declared (confined to the report's prefix by
    // loadReportManifest) can be read. The type comes from a short allowlist, not the
    // manifest, so a tampered entry cannot make the browser treat the bytes as a document.
    const PICTURE_CONTENT_TYPES = new Set(['image/png', 'image/jpeg', 'image/gif', 'image/webp']);
    app.get('/api/reports/:reportId/pages/:pageNumber/pictures/:pictureIndex/image', async (req, res) => {
        try {
            const { manifest } = await loadReportManifest(req, req.params.reportId);
            const page = (manifest.pages || []).find(item => String(item.page_number) === req.params.pageNumber);
            if (!page) return res.status(404).json({ error: 'Page not found' });
            if (!/^(0|[1-9][0-9]*)$/.test(req.params.pictureIndex)) {
                return res.status(400).json({ error: 'Invalid picture index' });
            }
            const picture = (page.workbook_pictures || [])[Number(req.params.pictureIndex)];
            if (!picture?.image_key) return res.status(404).json({ error: 'Picture not found' });
            const contentType = PICTURE_CONTENT_TYPES.has(picture.content_type) ? picture.content_type : 'image/png';
            await sendReportObject(res, picture.image_key, contentType);
        } catch (e) {
            if (!res.headersSent) res.status(e.status || 500).json({ error: e.message });
        }
    });

    // One specialist's result as the report was built from it. The caller names a
    // position in the manifest's list, never a key or URI, so only objects the
    // owner's own manifest declared (and loadReportManifest confined to the
    // report's prefix) can be read.
    app.get('/api/reports/:reportId/pages/:pageNumber/specialists/:specialistIndex/output', async (req, res) => {
        try {
            const { manifest } = await loadReportManifest(req, req.params.reportId);
            const page = (manifest.pages || []).find(item => String(item.page_number) === req.params.pageNumber);
            if (!page) return res.status(404).json({ error: 'Page not found' });
            if (!/^(0|[1-9][0-9]*)$/.test(req.params.specialistIndex)) {
                return res.status(400).json({ error: 'Invalid specialist index' });
            }
            const specialist = (page.specialists || [])[Number(req.params.specialistIndex)];
            if (!specialist?.output_key) {
                return res.status(404).json({ error: 'Specialist output not retained' });
            }
            const contentType = specialist.output_key.endsWith('.json')
                ? 'application/json; charset=utf-8'
                : 'application/xml; charset=utf-8';
            await sendReportObject(res, specialist.output_key, contentType);
        } catch (e) {
            if (!res.headersSent) res.status(e.status || 500).json({ error: e.message });
        }
    });

    app.get('/api/reports/:reportId/pages/:pageNumber/xml', async (req, res) => {
        try {
            const { manifest } = await loadReportManifest(req, req.params.reportId);
            const page = (manifest.pages || []).find(item => String(item.page_number) === req.params.pageNumber);
            if (!page) return res.status(404).json({ error: 'Page not found' });
            await sendReportObject(res, page.spine_key, 'application/xml; charset=utf-8');
        } catch (e) {
            if (!res.headersSent) res.status(e.status || 500).json({ error: e.message });
        }
    });

    app.get('/api/reports/:reportId/download', async (req, res) => {
        try {
            const { manifest, prefix } = await loadReportManifest(req, req.params.reportId);
            // The report is built before the agent finishes, so its timeline is added now.
            // The viewer shows "Preparing report" while this waits, so a wait is fine; a ceiling
            // keeps a stuck query from holding the download forever.
            const trace = await withTimeout(
                agentTraceFor(manifest, prefix),
                Number(process.env.AGENT_TRACE_DOWNLOAD_WAIT_MS) || 30000,
                { available: false, reason: 'Reading the agent trace took too long; open the Audit Trail to see it.' },
            );
            // Prices for the LLM Cost figures; the download still works without them.
            const prices = await listModelPrices().then(value => value.models).catch(() => null);
            const costs = { prices, steps: manifest.run_profile?.steps || [], manifest };
            await sendReportObject(res, manifest.html_key, 'text/html; charset=utf-8', reportDownloadFilename(manifest),
                html => injectAgentTrace(html, trace, costs));
        } catch (e) {
            if (!res.headersSent) res.status(e.status || 500).json({ error: e.message });
        }
    });

    app.get('/api/reports/:reportId/download.zip', async (req, res) => {
        try {
            const { manifest } = await loadReportManifest(req, req.params.reportId);
            if (!manifest.archive_key) return res.status(404).json({ error: 'Portable report package not available' });
            await sendReportObject(res, manifest.archive_key, 'application/zip', reportArchiveFilename(manifest));
        } catch (e) {
            if (!res.headersSent) res.status(e.status || 500).json({ error: e.message });
        }
    });

    // ── Chat Sessions ──

    // ── Job tracking (doc_id -> job_id -> subtask_id) ──

    // Job status is computed here rather than stored. Nothing rolls subtask
    // outcomes up into the job row: a roll-up write would race the page fan-out
    // (BADGERS invokes the same specialist once per page), and "did this job
    // succeed" when 9 of 10 pages worked is a reporting question, not a fact about
    // the record. Deriving it on read keeps that policy in exactly one place.
    const ORCHESTRATOR_SUBTASK = 'orchestrator';

    async function loadJobRecords(table, jobId) {
        const items = [];
        let key;
        do {
            const page = await ddbClient.send(new QueryCommand({
                TableName: table,
                KeyConditionExpression: 'job_id = :jid',
                ExpressionAttributeValues: { ':jid': jobId },
                ExclusiveStartKey: key,
            }));
            items.push(...(page.Items || []));
            key = page.LastEvaluatedKey;
        } while (key);
        return items;
    }

    function callerOwnsJob(items, user) {
        const ownerSub = user?.sub;
        if (!ownerSub) return false;
        // owner_sub is written only to the job-level record. A matching value on
        // a subtask is never sufficient to grant access.
        return items.some(item =>
            item.subtask_id === ORCHESTRATOR_SUBTASK && item.owner_sub === ownerSub
        );
    }

    function summarizeJob(items) {
        const jobRow = items.find(i => i.subtask_id === ORCHESTRATOR_SUBTASK) || null;
        const subtasks = items.filter(i => i.subtask_id !== ORCHESTRATOR_SUBTASK);

        const counts = { PENDING: 0, RUNNING: 0, COMPLETE: 0, FAILED: 0 };
        for (const s of subtasks) {
            if (s.status in counts) counts[s.status]++;
        }

        // FAILED wins over RUNNING: a partial failure is the thing an operator
        // needs to see, even while other pages are still in flight.
        let status = 'PENDING';
        if (subtasks.length === 0) status = jobRow ? 'PENDING' : 'UNKNOWN';
        else if (counts.FAILED > 0) status = counts.FAILED === subtasks.length ? 'FAILED' : 'PARTIAL';
        else if (counts.RUNNING > 0 || counts.PENDING > 0) status = 'RUNNING';
        else if (counts.COMPLETE === subtasks.length) status = 'COMPLETE';

        return {
            status,
            doc_id: jobRow?.doc_id || subtasks.find(s => s.doc_id)?.doc_id || '',
            session_id: jobRow?.session_id || '',
            reason: jobRow?.reason || '',
            started_at: jobRow?.started_at || '',
            // Bounded by the runtime before it was persisted. It describes
            // availability for this run, not the specialist calls that occurred.
            tool_scope: jobRow?.tool_scope || null,
            counts,
            total: subtasks.length,
            subtasks: subtasks
                .map(s => ({
                    subtask_id: s.subtask_id,
                    specialist: s.specialist || '',
                    image_identifier: s.image_identifier || '',
                    status: s.status || '',
                    // Populated on FAILED only; this is the "why" for a failed task.
                    error: s.error || '',
                    result_s3_key: s.result_s3_key || '',
                    started_at: s.started_at || '',
                    completed_at: s.completed_at || '',
                }))
                .sort((a, b) => a.subtask_id.localeCompare(b.subtask_id)),
        };
    }

    app.get('/api/jobs/:jobId', async (req, res) => {
        const table = jobsTable();
        if (!table) return res.status(503).json({ error: 'JOBS_TABLE_NAME not configured' });
        const { jobId } = req.params;
        if (!/^[a-zA-Z0-9-]{1,64}$/.test(jobId)) return res.status(400).json({ error: 'Invalid job id' });
        try {
            const items = await loadJobRecords(table, jobId);
            // Do not distinguish a missing job from a job owned by someone else.
            if (items.length === 0 || !callerOwnsJob(items, req.user)) {
                return res.status(404).json({ error: 'Job not found' });
            }
            res.json({ job_id: jobId, ...summarizeJob(items) });
        } catch (e) {
            res.status(500).json({ error: e.message });
        }
    });

    // ── Deleting a job ──
    // A job is one chat turn. Deleting it removes its job rows, the report built
    // from it, the document package the finalizer wrote for it, and every S3 result
    // its rows name. Only objects under prefixes derived from the caller's own owner
    // key and job id, or named by the caller's own job rows, are ever touched, and
    // the source upload (uploads/{doc_id}/) is left alone because other jobs on the
    // same document read it.

    function jobS3Targets(jobId, items, user) {
        const ownerKey = reportOwnerKey(user);
        const prefixes = new Set();
        const safeJob = jobId.replace(/[^A-Za-z0-9._-]/g, '-').replace(/^[-.]+|[-.]+$/g, '').slice(0, 80);
        const orchestrator = items.find(item => item.subtask_id === ORCHESTRATOR_SUBTASK);
        const reportIds = new Set([safeJob, orchestrator?.report_id].filter(validReportId));
        for (const reportId of reportIds) prefixes.add(`reports/${ownerKey}/${reportId}/`);
        if (safeJob) prefixes.add(`documents/${ownerKey}/${safeJob}/`);

        const objects = new Set();
        const own = `s3://${OUTPUT_BUCKET}/`;
        for (const item of items) {
            const uri = typeof item.result_s3_key === 'string' ? item.result_s3_key : '';
            if (!uri.startsWith(own)) continue;
            const key = uri.slice(own.length);
            // Reports and packages are removed by owner-scoped prefix above; a row can
            // never widen the deletion into another owner's area or climb out of a path.
            if (!key || key.includes('..') || key.endsWith('/')) continue;
            if (key.startsWith('reports/') || key.startsWith('documents/')) continue;
            objects.add(key);
            // The converter records only its first page image; the rest of the pages sit
            // beside it, so remove that page directory too.
            const pages = key.match(/^((?:temp\/[^/]+|operations\/.+\/pages))\/page_\d{3}\.b64$/);
            if (pages) prefixes.add(`${pages[1]}/`);
            // Native PDF report previews live beside the processor's page plan.
            // The plan is a job-owned result, so its own prefix is safe to remove.
            const nativePdf = key.match(/^(.+\/native_pdf)\/page_plan\.json$/);
            if (nativePdf) prefixes.add(`${nativePdf[1]}/`);
        }
        return { prefixes: [...prefixes], objects: [...objects] };
    }

    async function listKeys(prefix) {
        const keys = [];
        let token;
        do {
            const page = await s3Client.send(new ListObjectsV2Command({ Bucket: OUTPUT_BUCKET, Prefix: prefix, ContinuationToken: token }));
            keys.push(...(page.Contents || []).map(object => object.Key));
            token = page.IsTruncated ? page.NextContinuationToken : undefined;
        } while (token);
        return keys;
    }

    async function deleteKeys(keys) {
        let deleted = 0;
        for (let start = 0; start < keys.length; start += 1000) {
            const batch = keys.slice(start, start + 1000);
            const result = await s3Client.send(new DeleteObjectsCommand({
                Bucket: OUTPUT_BUCKET,
                Delete: { Objects: batch.map(Key => ({ Key })), Quiet: true },
            }));
            if (result?.Errors?.length) {
                throw new Error(`Could not delete ${result.Errors.length} S3 object(s): ${result.Errors[0].Code || 'error'}`);
            }
            deleted += batch.length;
        }
        return deleted;
    }

    // S3 goes first and the orchestrator row last, so a failure part-way leaves the
    // job visible and the same request can simply be repeated.
    app.delete('/api/jobs/:jobId', async (req, res) => {
        const table = jobsTable();
        if (!table) return res.status(503).json({ error: 'JOBS_TABLE_NAME not configured' });
        if (!OUTPUT_BUCKET) return res.status(503).json({ error: 'S3_OUTPUT_BUCKET not configured' });
        const { jobId } = req.params;
        if (!/^[a-zA-Z0-9-]{1,64}$/.test(jobId)) return res.status(400).json({ error: 'Invalid job id' });
        try {
            const items = await loadJobRecords(table, jobId);
            if (items.length === 0 || !callerOwnsJob(items, req.user)) {
                return res.status(404).json({ error: 'Job not found' });
            }
            const summary = summarizeJob(items);
            if (summary.status === 'RUNNING' && req.query?.force !== '1') {
                return res.status(409).json({ error: 'This job is still running', status: summary.status });
            }

            const { prefixes, objects } = jobS3Targets(jobId, items, req.user);
            const keys = new Set(objects);
            for (const prefix of prefixes) for (const key of await listKeys(prefix)) keys.add(key);
            const deletedObjects = await deleteKeys([...keys]);

            const ordered = [
                ...items.filter(item => item.subtask_id !== ORCHESTRATOR_SUBTASK),
                ...items.filter(item => item.subtask_id === ORCHESTRATOR_SUBTASK),
            ];
            let deletedRows = 0;
            for (const item of ordered) {
                await ddbClient.send(new DeleteCommand({ TableName: table, Key: { job_id: item.job_id, subtask_id: item.subtask_id } }));
                deletedRows++;
            }
            console.log(`[job] deleted job_id=${jobId} rows=${deletedRows} objects=${deletedObjects}`);
            res.json({ job_id: jobId, deleted_rows: deletedRows, deleted_objects: deletedObjects });
        } catch (e) {
            res.status(500).json({ error: e.message });
        }
    });

    // Every job owned by the caller for one document, newest first. Querying the
    // doc-index alone would treat a document ID as an authorization token.
    app.get('/api/jobs', async (req, res) => {
        const table = jobsTable();
        if (!table) return res.status(503).json({ error: 'JOBS_TABLE_NAME not configured' });
        const docId = req.query.doc_id;
        if (!docId || !/^[a-zA-Z0-9-]{1,64}$/.test(docId)) return res.status(400).json({ error: 'A valid doc_id query parameter is required' });
        const ownerSub = req.user?.sub;
        if (!ownerSub) return res.status(403).json({ error: 'Forbidden' });
        try {
            const jobIds = [];
            let key;
            do {
                const page = await ddbClient.send(new QueryCommand({
                    TableName: table,
                    IndexName: 'owner-index',
                    KeyConditionExpression: 'owner_sub = :owner',
                    FilterExpression: 'doc_id = :did',
                    ExpressionAttributeValues: { ':owner': ownerSub, ':did': docId },
                    ProjectionExpression: 'job_id',
                    ScanIndexForward: false,
                    ExclusiveStartKey: key,
                }));
                jobIds.push(...(page.Items || []).map(item => item.job_id).filter(Boolean));
                key = page.LastEvaluatedKey;
            } while (key);

            const jobs = [];
            for (const jobId of jobIds) {
                const items = await loadJobRecords(table, jobId);
                // The owner index finds candidates; the base-table orchestrator
                // row is still the final authority for each returned job.
                if (callerOwnsJob(items, req.user)) {
                    jobs.push({ job_id: jobId, ...summarizeJob(items) });
                }
            }
            res.json({
                doc_id: docId,
                jobs,
            });
        } catch (e) {
            res.status(500).json({ error: e.message });
        }
    });

    app.get('/api/chat-sessions', async (req, res) => {
        try {
            const ownerLogDir = chatLogDir(req.user);
            if (!ownerLogDir) return res.json([]);
            const files = (await readdir(ownerLogDir, { withFileTypes: true }))
                .filter(entry => entry.isFile() && entry.name.endsWith('.log'))
                .map(entry => entry.name.slice(0, -4))
                .sort()
                .reverse();
            res.json(files);
        } catch (e) {
            res.status(e.status || 500).json({ error: e.message });
        }
    });

    app.get('/api/chat-sessions/:sid', async (req, res) => {
        const sid = req.params.sid;
        if (!validChatSessionId(sid)) return res.status(400).json({ error: 'Invalid session id' });
        try {
            const ownerLogDir = chatLogDir(req.user);
            if (!ownerLogDir) return res.status(404).json({ error: 'Session not found' });
            const filePath = transcriptPath(ownerLogDir, sid);
            res.json({ content: await readFile(filePath, { encoding: 'utf8', flag: constants.O_RDONLY | constants.O_NOFOLLOW }) });
        } catch (e) {
            if (e.code === 'ENOENT') return res.status(404).json({ error: 'Session not found' });
            res.status(e.status || 500).json({ error: e.message });
        }
    });

    // ── Specialists ──

    const BUILTIN_MANIFESTS_DIR = resolve(DEPLOY_DIR, 's3_files', 'manifests');
    const BUILTIN_PROMPTS_DIR = resolve(DEPLOY_DIR, 's3_files', 'prompts');
    const CUSTOM_SPECIALISTS_DIR = resolve(DEPLOY_DIR, 'custom_specialists');
    const CUSTOM_MANIFESTS_DIR = resolve(CUSTOM_SPECIALISTS_DIR, 'manifests');
    const CUSTOM_PROMPTS_DIR = resolve(CUSTOM_SPECIALISTS_DIR, 'prompts');

    const specialistName = (raw) => {
        const name = String(raw || '').replace(/[^a-zA-Z0-9_-]/g, '');
        return name || null;
    };

    function specialistFiles(rawName) {
        const name = specialistName(rawName);
        if (!name) return null;
        const builtinManifest = resolve(BUILTIN_MANIFESTS_DIR, `${name}.json`);
        const customManifest = resolve(CUSTOM_MANIFESTS_DIR, `${name}.json`);
        if (isInside(BUILTIN_MANIFESTS_DIR, builtinManifest) && existsSync(builtinManifest)) {
            return {
                manifestPath: builtinManifest,
                promptsDir: resolve(BUILTIN_PROMPTS_DIR, name),
                promptsBase: BUILTIN_PROMPTS_DIR,
                source: 'built_in',
            };
        }
        if (isInside(CUSTOM_MANIFESTS_DIR, customManifest) && existsSync(customManifest)) {
            return {
                manifestPath: customManifest,
                promptsDir: resolve(CUSTOM_PROMPTS_DIR, name),
                promptsBase: CUSTOM_PROMPTS_DIR,
                source: 'custom_inline',
            };
        }
        return null;
    }

    app.get('/api/specialists', async (_req, res) => {
        try {
            const list = async (dir, source) => {
                try {
                    return (await readdir(dir))
                        .filter((file) => file.endsWith('.json'))
                        .map((file) => ({
                            name: file.replace('.json', ''),
                            source,
                            ...(source === 'custom_inline'
                                ? { implementation: 'inline_lambda' }
                                : {}),
                        }));
                } catch {
                    return [];
                }
            };
            const builtin = await list(BUILTIN_MANIFESTS_DIR, 'built_in');
            const custom = await list(CUSTOM_MANIFESTS_DIR, 'custom_inline');
            const builtinNames = new Set(builtin.map((item) => item.name));
            res.json([...builtin, ...custom.filter((item) => !builtinNames.has(item.name))]
                .sort((left, right) => left.name.localeCompare(right.name)));
        } catch {
            res.json([]);
        }
    });

    app.get('/api/specialists/:name/prompts', async (req, res) => {
        const files = specialistFiles(req.params.name);
        if (!files) return res.status(404).json({ error: 'Specialist not found' });
        try {
            const manifest = JSON.parse(await readFile(files.manifestPath, 'utf-8'));
            const promptFiles = manifest.specialist?.prompt_files || [];
            const result = {};
            for (const relPath of promptFiles) {
                // 'shared/<file>' is rooted at prompts/shared; every other entry is the specialist's own.
                const fullPath = relPath.startsWith('shared/')
                    ? resolve(files.promptsBase, relPath)
                    : resolve(files.promptsDir, relPath);
                const normalizedPath = realpathSync(fullPath);
                const normalizedBase = realpathSync(files.promptsBase);
                // Verify the normalized path is within the allowed prompts directory
                if (!isInside(normalizedBase, normalizedPath)) continue;
                const fileName = relPath;
                try { result[fileName] = await readFile(fullPath, 'utf-8'); } catch { }
            }
            res.json({ source: files.source, prompts: result });
        } catch {
            res.json({ source: files.source, prompts: {} });
        }
    });

    app.put('/api/specialists/:name/prompts', async (req, res) => {
        const files = specialistFiles(req.params.name);
        if (!files) return res.status(404).json({ error: 'Specialist not found' });
        try {
            const edits = req.body || {};
            const manifest = JSON.parse(await readFile(files.manifestPath, 'utf-8'));
            const allowed = new Set(manifest.specialist?.prompt_files || []);
            for (const [fileName, content] of Object.entries(edits)) {
                if (!allowed.has(fileName) || typeof content !== 'string') continue;
                const fullPath = fileName.startsWith('shared/')
                    ? resolve(files.promptsBase, fileName)
                    : resolve(files.promptsDir, fileName);
                // Normalize and verify the path is within the allowed directory
                const normalizedPath = realpathSync(fullPath);
                const normalizedBase = realpathSync(files.promptsBase);
                if (!isInside(normalizedBase, normalizedPath)) continue;
                await writeFile(fullPath, content, 'utf-8');
            }
            res.json({ ok: true, source: files.source });
        } catch (e) { res.status(500).json({ error: e.message }); }
    });

    // ── Observability ──

    app.post('/api/observability', async (req, res) => {
        const { session_id } = req.body;
        if (!session_id?.trim()) return res.json({ error: 'Please enter a Session ID' });
        const sid = session_id.trim();
        const safeSid = Array.from(sid).filter(c => /[a-zA-Z0-9_\-:.]/.test(c)).join('');
        if (!safeSid || safeSid !== sid) return res.json({ error: 'Session ID contains invalid characters' });
        // CloudWatch spans can contain prompts, tool inputs, and tool outputs.
        // A session ID therefore remains a correlation identifier, not an
        // authorization credential. Only permit traces for a transcript in the
        // caller-specific log namespace.
        try {
            const ownerLogDir = chatLogDir(req.user);
            if (!ownerLogDir || !existsSync(transcriptPath(ownerLogDir, sid))) return res.status(404).json({ error: 'Session not found' });
        } catch {
            return res.status(403).json({ error: 'Forbidden' });
        }
        const hoursBack = Math.min(Math.max(parseInt(req.body.hours_back) || 24, 1), 720);
        const endTime = Date.now();
        const startTime = endTime - hoursBack * 60 * 60 * 1000;

        let clientDisconnected = false;
        res.on('close', () => { clientDisconnected = true; });

        try {
            const out = [];
            out.push('='.repeat(70), `SESSION: ${sid}`, '='.repeat(70), '');

            // Step 1: Find trace IDs
            let results = await cwQuery(
                `fields traceId, name, @timestamp | filter attributes.\`aws.bedrock.agentcore.session_id\` = '${safeSid}' or attributes.\`session.id\` = '${safeSid}' or attributes.\`rpc.request.metadata.x-amzn-bedrock-agentcore-runtime-session-id\` = '${safeSid}' | stats count() as cnt, min(@timestamp) as first_seen, max(@timestamp) as last_seen by traceId | sort first_seen asc`,
                startTime, endTime, 10000, () => clientDisconnected
            );
            if (!results.length) {
                results = await cwQuery(`fields traceId, name, @message | filter @message like '${safeSid}' | stats count() as cnt by traceId | sort cnt desc`, startTime, endTime, 10000, () => clientDisconnected);
            }

            const traceIds = [];
            for (const row of results) {
                const obj = Object.fromEntries(row.map(f => [f.field, f.value]));
                if (obj.traceId) {
                    const safeTraceId = obj.traceId.replace(/[^a-zA-Z0-9_\-:.]/g, '');
                    if (safeTraceId === obj.traceId) { traceIds.push(safeTraceId); out.push(`Trace: ${safeTraceId}  spans=${obj.cnt || '?'}`); }
                }
            }
            if (!traceIds.length) return res.json({ output: `No traces found for session ${sid}\n\nSearched: last ${hoursBack} hours` });
            out.push(`\nFound ${traceIds.length} trace(s)`, '');

            // Step 2: Fetch spans
            const allSpans = [];
            for (const tid of traceIds) {
                const spanResults = await cwQuery(`fields @message | filter traceId = '${tid}' | sort @timestamp asc | limit 10000`, startTime, endTime, 10000, () => clientDisconnected);
                for (const row of spanResults) {
                    for (const f of row) {
                        if (f.field === '@message') { try { const doc = JSON.parse(f.value); doc._traceId = tid; allSpans.push(doc); } catch { } }
                    }
                }
            }
            out.push(`Total Spans: ${allSpans.length}`);

            // Step 3: Extract events and stats
            const allEvents = [];
            const spanWithEvents = {};
            let totalInput = 0, totalOutput = 0;
            const models = new Set();
            const toolsList = [];

            for (const doc of allSpans) {
                const name = doc.name || '?';
                const attrs = doc.attributes || {};
                const events = doc.events || [];
                if (attrs['gen_ai.usage.input_tokens']) totalInput = Math.max(totalInput, +attrs['gen_ai.usage.input_tokens']);
                if (attrs['gen_ai.usage.output_tokens']) totalOutput = Math.max(totalOutput, +attrs['gen_ai.usage.output_tokens']);
                if (attrs['gen_ai.request.model']) models.add(attrs['gen_ai.request.model']);
                if (events.length) spanWithEvents[name] = (spanWithEvents[name] || 0) + events.length;
                for (const evt of events) {
                    const evtAttrs = evt.attributes || {};
                    const content = evtAttrs.content || evtAttrs.message || '';
                    if (typeof content === 'string' && content.includes('toolUse')) {
                        const matches = content.match(/"name":\s*"([^"]+)"/g) || [];
                        toolsList.push(...matches.map(m => m.match(/"name":\s*"([^"]+)"/)[1]));
                    }
                    let ts = '';
                    try { ts = new Date(+evt.timeUnixNano / 1e6).toISOString().slice(11, 23); } catch { }
                    allEvents.push({ traceId: doc._traceId, spanName: name, spanId: doc.spanId || '', eventName: evt.name || 'unnamed', eventTime: ts, eventTimeNs: evt.timeUnixNano || '0', eventAttrs: evtAttrs });
                }
            }
            allEvents.sort((a, b) => (BigInt(a.eventTimeNs) < BigInt(b.eventTimeNs) ? -1 : 1));

            out.push(`Total Events: ${allEvents.length}`, '', '── Token Usage ──');
            out.push(`  Input:  ${totalInput.toLocaleString()}`, `  Output: ${totalOutput.toLocaleString()}`, `  Total:  ${(totalInput + totalOutput).toLocaleString()}`, '');
            if (models.size) { out.push('── Models Used ──'); for (const m of [...models].sort()) out.push(`  • ${m}`); out.push(''); }
            if (toolsList.length) {
                out.push('── Tools Called ──');
                const counts = {};
                toolsList.forEach(t => counts[t] = (counts[t] || 0) + 1);
                Object.entries(counts).sort((a, b) => b[1] - a[1]).forEach(([t, c]) => out.push(`  ${t}: ${c}x`));
                out.push('');
            }
            out.push('── Event Types ──');
            const evtCounts = {};
            allEvents.forEach(e => evtCounts[e.eventName] = (evtCounts[e.eventName] || 0) + 1);
            Object.entries(evtCounts).sort((a, b) => b[1] - a[1]).forEach(([n, c]) => out.push(`  ${String(c).padStart(4)}  ${n}`));
            out.push('');
            out.push('── Span Types (with events) ──');
            Object.entries(spanWithEvents).sort((a, b) => b[1] - a[1]).slice(0, 15).forEach(([n, c]) => out.push(`  ${String(c).padStart(4)}  ${n}`));
            out.push('');

            // Event timeline
            out.push('='.repeat(70), `EVENT TIMELINE (${allEvents.length} events)`, '='.repeat(70));
            allEvents.slice(0, 150).forEach((evt, i) => {
                const content = evt.eventAttrs.content || evt.eventAttrs.message || evt.eventAttrs.body || '';
                let summary = '';
                if (typeof content === 'string') {
                    if (content.includes('toolUse')) { const m = content.match(/"name":\s*"([^"]+)"/g) || []; summary = `tools=[${m.map(x => x.match(/"name":\s*"([^"]+)"/)[1]).join(', ')}]`; }
                    else if (content.includes('toolResult')) summary = '[tool result]';
                    else if (content.length > 120) summary = content.slice(0, 120) + '...';
                    else if (content) summary = content;
                }
                if (!summary && Object.keys(evt.eventAttrs).length) summary = JSON.stringify(evt.eventAttrs).slice(0, 120);
                out.push(`\n[${String(i + 1).padStart(3)}] ${evt.eventTime}  ${evt.eventName}`);
                out.push(`      span: ${evt.spanName}`);
                if (summary) out.push(`      ${summary}`);
            });
            if (allEvents.length > 150) out.push(`\n... and ${allEvents.length - 150} more events`);
            res.json({ output: out.join('\n') });
        } catch (e) { res.json({ error: e.message }); }
    });

    // ── Pricing Config ──

    // The file supplies `ingestion`, `presets` and `specialist_defaults` — calculator inputs
    // with no equivalent anywhere else. The `models` block is NOT in the file: it is built
    // from the same registry × SSM join that backs GET /api/models, so the calculator cannot
    // price a model this deployment has no profile for, and prices cannot drift from the
    // registry the way the checked-in copy did.
    app.get('/api/pricing-config', async (_req, res) => {
        const configPath = resolve(CONFIG_DIR, 'pricing_config.json');
        try {
            const config = JSON.parse(await readFile(configPath, 'utf-8'));
            const models = await listModels(ENV);
            config.models = Object.fromEntries(models.map((m) => [
                m.model_id,
                {
                    name: m.display_name,
                    input_cost_per_million: m.price_in,
                    output_cost_per_million: m.price_out,
                },
            ]));
            res.json(config);
        } catch (e) {
            res.status(500).json({ error: 'Failed to load pricing config: ' + e.message });
        }
    });

    // Wizard routes live in ./wizard.js, mounted separately from index.js.

    // ── Evaluator ──

    app.get('/api/eval/sessions', async (req, res) => {
        if (!OUTPUT_BUCKET) return res.json([]);
        const jobsBySession = await callerOwnedEvaluationJobs(req.user);
        const sessions = [...jobsBySession.entries()]
            .filter(([, records]) => evaluationSessionResults(records).length > 0)
            .map(([sessionId]) => sessionId)
            .sort()
            .reverse();
        res.json(sessions);
    });

    app.get('/api/eval/sessions/:sid', async (req, res) => {
        if (!OUTPUT_BUCKET) return res.json({ results: [], run: null, ratings: {} });
        const sid = req.params.sid;
        if (!validSessionId(sid)) return res.status(400).json({ error: 'Invalid session id' });
        const jobsBySession = await callerOwnedEvaluationJobs(req.user);
        const jobRecords = jobsBySession.get(sid);
        if (!jobRecords) {
            return res.status(404).json({ error: 'Session not found' });
        }
        try {
            const results = evaluationSessionResults(jobRecords);

            let ratings = {};
            try {
                const evalData = await s3GetJson(OUTPUT_BUCKET, evaluationRatingsKey(req.user, sid));
                for (const ev of evalData.evaluations || []) {
                    const result = results.find(candidate => (
                        candidate.artifact_id === ev.artifact_id
                        || (!ev.artifact_id && candidate.filename === ev.result_file)
                    ));
                    if (result) ratings[result.artifact_id] = ev.responses || {};
                }
            } catch { }

            res.json({
                results: publicEvaluationResults(results),
                run: evaluationRunSummary(results),
                ratings,
            });
        } catch (e) { res.json({ results: [], run: null, ratings: {} }); }
    });

    app.get('/api/eval/sessions/:sid/results/:resultIndex', async (req, res) => {
        if (!OUTPUT_BUCKET) return res.status(503).json({ error: 'S3_OUTPUT_BUCKET not configured' });
        const sid = req.params.sid;
        if (!validSessionId(sid)) return res.status(400).json({ error: 'Invalid session id' });
        if (!/^(0|[1-9][0-9]*)$/.test(req.params.resultIndex)) {
            return res.status(400).json({ error: 'Invalid result index' });
        }
        const jobsBySession = await callerOwnedEvaluationJobs(req.user);
        const jobRecords = jobsBySession.get(sid);
        if (!jobRecords) {
            return res.status(404).json({ error: 'Session not found' });
        }
        try {
            const results = evaluationSessionResults(jobRecords);
            const result = results[Number(req.params.resultIndex)];
            if (!result) return res.status(404).json({ error: 'Result not found' });
            const resp = await s3Client.send(new GetObjectCommand({ Bucket: OUTPUT_BUCKET, Key: result.key }));
            res.json({ content: await resp.Body.transformToString() });
        } catch {
            res.status(404).json({ error: 'Result not found' });
        }
    });

    app.get('/api/eval/manifest-eval/:specialist', async (req, res) => {
        if (!CONFIG_BUCKET) return res.json({ evaluation: null });
        const name = req.params.specialist.replace(/[^a-zA-Z0-9_-]/g, '');
        for (const prefix of ['manifests', 'custom-specialists/manifests']) {
            try { const manifest = await s3GetJson(CONFIG_BUCKET, `${prefix}/${name}.json`); return res.json({ evaluation: manifest.evaluation || null }); } catch { }
        }
        res.json({ evaluation: null });
    });

    app.put('/api/eval/sessions/:sid/ratings', async (req, res) => {
        if (!OUTPUT_BUCKET) return res.json({ ok: false });
        const sid = req.params.sid;
        if (!validSessionId(sid)) return res.status(400).json({ error: 'Invalid session id' });
        if (!/^(0|[1-9][0-9]*)$/.test(String(req.body?.result_index))) {
            return res.status(400).json({ error: 'Invalid result index' });
        }
        const jobsBySession = await callerOwnedEvaluationJobs(req.user);
        const jobRecords = jobsBySession.get(sid);
        if (!jobRecords) {
            return res.status(404).json({ error: 'Session not found' });
        }
        try {
            const results = evaluationSessionResults(jobRecords);
            const result = results[Number(req.body.result_index)];
            if (!result) return res.status(404).json({ error: 'Result not found' });
            const responses = req.body?.responses;
            if (!responses || typeof responses !== 'object' || Array.isArray(responses)) {
                return res.status(400).json({ error: 'Invalid evaluation responses' });
            }
            // A rating is a few short answers. The request limit is far higher, so cap what is
            // stored under the caller's own rating file.
            if (Buffer.byteLength(JSON.stringify(responses), 'utf8') > MAX_RATING_RESPONSES_BYTES) {
                return res.status(413).json({ error: 'Evaluation responses are too large' });
            }
            const evalKey = evaluationRatingsKey(req.user, sid);
            let existing = { evaluations: [] };
            try { existing = await s3GetJson(OUTPUT_BUCKET, evalKey); } catch { }
            if (!existing.evaluations) existing.evaluations = [];
            const now = new Date();
            const entry = {
                artifact_id: result.artifact_id,
                result_file: result.filename,
                specialist: result.specialist,
                responses,
                evaluated_at: now.toISOString(),
                evaluated_at_readable: now.toISOString().slice(0, 16),
            };
            const idx = existing.evaluations.findIndex(e => (
                e.artifact_id === result.artifact_id
                || (!e.artifact_id && e.result_file === result.filename)
            ));
            if (idx >= 0) existing.evaluations[idx] = entry; else existing.evaluations.push(entry);
            existing.last_updated = now.toISOString();
            await s3Client.send(new PutObjectCommand({ Bucket: OUTPUT_BUCKET, Key: evalKey, Body: JSON.stringify(existing, null, 2), ContentType: 'application/json' }));
            res.json({ ok: true });
        } catch (e) { res.json({ ok: false, error: e.message }); }
    });
}
