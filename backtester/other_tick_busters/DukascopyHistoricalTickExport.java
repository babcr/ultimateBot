import com.dukascopy.api.*;
import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.channels.FileLock;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.text.ParseException;
import java.text.SimpleDateFormat;
import java.util.ArrayDeque;
import java.util.Calendar;
import java.util.Date;
import java.util.Deque;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TimeZone;
import java.util.Timer;
import java.util.TimerTask;
import java.util.UUID;
import java.util.concurrent.Callable;

/**
 * Export historique authentifie depuis JForex vers des TSV journaliers sur disque.
 *
 * Chaque fichier journalier contient des trames START/QUOTE/STOP compatibles avec
 * le contrat tabulaire du bridge live, afin qu'un importeur Python puisse ensuite
 * reconstituer la base parquet mensuelle sous C:\ticks sans repasser par le flux
 * historique public Dukascopy.
 */
@RequiresFullAccess
public class DukascopyHistoricalTickExport implements IStrategy {
    private static final TimeZone GMT = TimeZone.getTimeZone("GMT");
    private static final long DAY_MS = Period.DAILY.getInterval();

    @Configurable("Instruments CSV")
    public String instrumentsCsv = "EURUSD,USDJPY,GBPUSD,USDCAD,USDCHF";

    @Configurable("Dossier de sortie")
    public String outputDirectory = "C:\\jforex_history";

    @Configurable("Debut GMT yyyy-MM-dd")
    public String startDate = "2015-01-01";

    @Configurable("Fin GMT yyyy-MM-dd inclus (vide = dernier jour UTC cloture)")
    public String endDate = "";

    @Configurable("Reecrire les jours existants")
    public boolean overwriteExistingDays = false;

    @Configurable("Stopper la strategie a la fin")
    public boolean stopWhenDone = true;

    @Configurable("Reessais sur tick invalide (-1 = illimite, 0 = aucun)")
    public int maxInvalidTickRetries = -1;

    @Configurable("Delai entre reessais en secondes")
    public int invalidTickRetryDelaySeconds = 5;

    private final Deque<ExportJob> pendingJobs = new ArrayDeque<ExportJob>();
    private final Map<Instrument, Integer> exportedDaysByInstrument = new LinkedHashMap<Instrument, Integer>();
    private final Map<Instrument, Long> exportedTicksByInstrument = new LinkedHashMap<Instrument, Long>();
    private final String session = UUID.randomUUID().toString();

    private IContext context;
    private IHistory history;
    private IConsole console;
    private Path baseOutputDirectory;
    private FileChannel lockChannel;
    private FileLock exportLock;

    private int queuedDays = 0;
    private int skippedDays = 0;
    private int unavailableYears = 0;
    private int unavailableDays = 0;
    private int completedDays = 0;
    private long completedQuotes = 0;
    private volatile boolean stopping = false;
    private String asyncFailureMessage = null;
    private Exception asyncFailure = null;
    private DayWriter activeWriter = null;
    private Timer retryTimer = null;
    private boolean retryPending = false;
    private long retryAttempts = 0;

    @Override
    public synchronized void onStart(IContext context) throws JFException {
        this.context = context;
        this.history = context.getHistory();
        this.console = context.getConsole();

        try {
            if (maxInvalidTickRetries < -1 || invalidTickRetryDelaySeconds < 0) {
                throw new IllegalArgumentException("Reessais attendus >= -1 et delai attendu >= 0");
            }
            baseOutputDirectory = Paths.get(outputDirectory);
            Files.createDirectories(baseOutputDirectory);
            lockChannel = FileChannel.open(baseOutputDirectory.resolve(".history-export.lock"),
                    StandardOpenOption.CREATE, StandardOpenOption.WRITE);
            exportLock = lockChannel.tryLock();
            if (exportLock == null) {
                throw new IOException("Un autre export utilise deja " + baseOutputDirectory);
            }

            Set<Instrument> instruments = parseInstruments(instrumentsCsv);
            long startInclusive = parseUtcDate(startDate);
            long endExclusive = computeEndExclusive(endDate);
            if (startInclusive >= endExclusive) {
                throw new IllegalArgumentException("La fenetre demandee est vide");
            }

            Set<Instrument> subscribedInstruments = subscribeAndFilterInstruments(instruments);
            planJobs(subscribedInstruments, startInclusive, endExclusive);

            print(String.format(
                    Locale.US,
                    "[history-export] instruments=%d queued_days=%d skipped_days=%d start=%s end_exclusive=%s output=%s",
                    subscribedInstruments.size(),
                    queuedDays,
                    skippedDays,
                    formatUtcDay(startInclusive),
                    formatUtcDay(endExclusive),
                    baseOutputDirectory));

            if (pendingJobs.isEmpty()) {
                print("[history-export] Rien a exporter.");
                printSummary();
                if (stopWhenDone) {
                    context.stop();
                }
                return;
            }

            startNextJob();
        } catch (Exception error) {
            stopping = true;
            cancelRetries();
            if (activeWriter != null) {
                activeWriter.abortQuietly();
                activeWriter = null;
            }
            releaseExportLock();
            throw new JFException("Impossible de demarrer l'export historique : " + error.getMessage(), error);
        }
    }

    private synchronized void startNextJob() {
        if (stopping || retryPending) {
            return;
        }
        if (pendingJobs.isEmpty()) {
            cancelRetries();
            print("[history-export] Export termine.");
            printSummary();
            if (stopWhenDone) {
                context.stop();
            }
            return;
        }

        final ExportJob job = pendingJobs.removeFirst();
        final DayWriter writer;
        try {
            writer = new DayWriter(job.targetPath, job.instrument, session, job.startInclusiveMs);
            activeWriter = writer;
        } catch (IOException error) {
            abortStrategy("Impossible d'ouvrir le fichier cible " + job.targetPath, error);
            return;
        }

        print(String.format(
                Locale.US,
                "[history-export] start instrument=%s day=%s file=%s remaining=%d",
                job.instrument,
                formatUtcDay(job.startInclusiveMs),
                job.targetPath,
                pendingJobs.size()));

        try {
            history.readTicks(
                    job.instrument,
                    job.startInclusiveMs,
                    job.endExclusiveMs - 1,
                    new LoadingDataListener() {
                        @Override
                        public void newTick(Instrument instrument, long time, double ask, double bid,
                                            double askVol, double bidVol) {
                            synchronized (DukascopyHistoricalTickExport.this) {
                                if (stopping || activeWriter != writer) {
                                    return;
                                }
                                try {
                                    if (!job.instrument.equals(instrument)) {
                                        throw new IOException("Instrument inattendu: " + instrument);
                                    }
                                    writer.writeQuote(time, bid, ask, bidVol, askVol);
                                } catch (IOException error) {
                                    String message = "Tick invalide ou ecriture impossible pour " + job.instrument
                                            + " " + formatUtcDay(job.startInclusiveMs) + " time=" + time;
                                    if (error instanceof InvalidTickException
                                            && retryInvalidTick(job, writer, message, error)) {
                                        return;
                                    }
                                    recordAsyncFailure(message, error);
                                    abortStrategy(asyncFailureMessage, error);
                                }
                            }
                        }

                        @Override
                        public void newBar(Instrument instrument, Period period, OfferSide side, long time,
                                           double open, double close, double low, double high, double vol) {
                            // Aucun bar attendu ici.
                        }
                    },
                    new LoadingProgressListener() {
                        @Override
                        public void dataLoaded(long start, long end, long currentPosition, String information) {
                            // Progression volontairement silencieuse pour ne pas noyer le journal.
                        }

                        @Override
                        public void loadingFinished(boolean allDataLoaded, long start, long end, long currentPosition) {
                            completeJob(job, writer, allDataLoaded);
                        }

                        @Override
                        public boolean stopJob() {
                            synchronized (DukascopyHistoricalTickExport.this) {
                                return stopping || activeWriter != writer;
                            }
                        }
                    });
        } catch (JFException error) {
            if (stopping || activeWriter != writer) {
                return;
            }
            writer.abortQuietly();
            activeWriter = null;
            abortStrategy(
                    "Lecture historique impossible pour " + job.instrument + " " + formatUtcDay(job.startInclusiveMs),
                    error);
        }
    }

    private boolean retryInvalidTick(final ExportJob job, DayWriter writer, String message, IOException error) {
        if (maxInvalidTickRetries >= 0 && job.retries >= maxInvalidTickRetries) {
            err("[history-export] limite de reessais atteinte pour " + job.instrument
                    + " " + formatUtcDay(job.startInclusiveMs) + " retries=" + job.retries);
            return false;
        }
        writer.abortQuietly();
        activeWriter = null;
        job.retries++;
        retryAttempts++;
        pendingJobs.addFirst(job);
        retryPending = true;
        err(String.format(Locale.US,
                "[history-export] retry instrument=%s day=%s retry=%d max_retries=%s delay_seconds=%d reason=%s : %s",
                job.instrument, formatUtcDay(job.startInclusiveMs), job.retries,
                maxInvalidTickRetries < 0 ? "unlimited" : Integer.toString(maxInvalidTickRetries),
                invalidTickRetryDelaySeconds, message, error.getMessage()));
        try {
            if (retryTimer == null) {
                retryTimer = new Timer("jforex-history-retry", true);
            }
            retryTimer.schedule(new TimerTask() {
                @Override
                public void run() {
                    try {
                        context.executeTask(new Callable<Void>() {
                            @Override
                            public Void call() {
                                synchronized (DukascopyHistoricalTickExport.this) {
                                    if (!stopping && retryPending) {
                                        retryPending = false;
                                        startNextJob();
                                    }
                                }
                                return null;
                            }
                        });
                    } catch (RuntimeException schedulingError) {
                        synchronized (DukascopyHistoricalTickExport.this) {
                            if (!stopping && retryPending) {
                                abortStrategy("Impossible de lancer le reessai pour " + job.instrument,
                                        schedulingError);
                            }
                        }
                    }
                }
            }, invalidTickRetryDelaySeconds * 1000L);
        } catch (RuntimeException schedulingError) {
            abortStrategy("Impossible de programmer le reessai pour " + job.instrument, schedulingError);
        }
        return true;
    }

    private void cancelRetries() {
        retryPending = false;
        if (retryTimer != null) {
            retryTimer.cancel();
            retryTimer = null;
        }
    }

    private synchronized void completeJob(ExportJob job, DayWriter writer, boolean allDataLoaded) {
        // Un callback tardif ne doit ni publier un jour interrompu ni lancer le suivant.
        if (activeWriter != writer) {
            return;
        }
        if (asyncFailure != null) {
            writer.abortQuietly();
            activeWriter = null;
            abortStrategy(asyncFailureMessage, asyncFailure);
            return;
        }
        if (stopping) {
            writer.abortQuietly();
            activeWriter = null;
            return;
        }
        if (!allDataLoaded) {
            writer.abortQuietly();
            activeWriter = null;
            abortStrategy(
                    "Chargement incomplet pour " + job.instrument + " " + formatUtcDay(job.startInclusiveMs),
                    null);
            return;
        }

        try {
            writer.finish(job.endExclusiveMs - 1);
            activeWriter = null;
        } catch (IOException error) {
            writer.abortQuietly();
            activeWriter = null;
            abortStrategy(
                    "Finalisation impossible pour " + job.instrument + " " + formatUtcDay(job.startInclusiveMs),
                    error);
            return;
        }

        completedDays++;
        completedQuotes += writer.getQuoteCount();
        exportedDaysByInstrument.put(job.instrument, exportedDaysByInstrument.get(job.instrument) + 1);
        exportedTicksByInstrument.put(job.instrument, exportedTicksByInstrument.get(job.instrument) + writer.getQuoteCount());

        print(String.format(
                Locale.US,
                "[history-export] done instrument=%s day=%s quotes=%d file=%s",
                job.instrument,
                formatUtcDay(job.startInclusiveMs),
                writer.getQuoteCount(),
                job.targetPath));

        startNextJob();
    }

    private void planJobs(Set<Instrument> instruments, long startInclusive, long endExclusive) throws IOException {
        for (Instrument instrument : instruments) {
            exportedDaysByInstrument.put(instrument, 0);
            exportedTicksByInstrument.put(instrument, 0L);
            long firstTick = context.getDataService().getTimeOfFirstTick(instrument);
            if (firstTick < 0) {
                throw new IllegalStateException("Date du premier tick invalide pour " + instrument + ": " + firstTick);
            }
            for (long yearStart = startInclusive; yearStart < endExclusive;) {
                long yearEnd = Math.min(nextUtcYear(yearStart), endExclusive);
                if (firstTick >= yearEnd) {
                    unavailableYears++;
                    unavailableDays += (int) ((yearEnd - yearStart) / DAY_MS);
                    print(String.format(Locale.US,
                            "[history-export] skip_year instrument=%s year=%s reason=no_tick_history first_available=%s",
                            instrument, formatUtcDay(yearStart).substring(0, 4),
                            firstTick == Long.MAX_VALUE ? "none" : formatUtcDay(firstTick)));
                    yearStart = yearEnd;
                    continue;
                }
                long availableStart = Math.max(yearStart, floorUtcDay(firstTick));
                if (availableStart > yearStart) {
                    unavailableDays += (int) ((availableStart - yearStart) / DAY_MS);
                    print(String.format(Locale.US,
                            "[history-export] partial_year instrument=%s year=%s first_available_day=%s",
                            instrument, formatUtcDay(yearStart).substring(0, 4), formatUtcDay(availableStart)));
                }
                planAvailableDays(instrument, availableStart, yearEnd);
                yearStart = yearEnd;
            }
        }
    }

    private void planAvailableDays(Instrument instrument, long startInclusive, long endExclusive) throws IOException {
        for (long dayStart = startInclusive; dayStart < endExclusive; dayStart += DAY_MS) {
            ExportJob job = buildJob(instrument, dayStart);
            Path tempPath = tempPath(job.targetPath);
            if (!overwriteExistingDays && Files.exists(job.targetPath)) {
                try {
                    validateDayFile(job.targetPath, instrument.toString().replace("/", ""), dayStart);
                    Files.deleteIfExists(tempPath);
                    skippedDays++;
                    continue;
                } catch (IOException error) {
                    err("[history-export] jour invalide, a reexporter: " + job.targetPath
                            + " : " + error.getMessage());
                }
            }
            if (Files.exists(tempPath)) {
                Files.delete(tempPath);
            }
            pendingJobs.addLast(job);
            queuedDays++;
        }
    }

    private ExportJob buildJob(Instrument instrument, long dayStart) {
        Calendar calendar = Calendar.getInstance(GMT);
        calendar.setTimeInMillis(dayStart);
        String symbol = instrument.toString().replace("/", "");
        String year = String.format(Locale.US, "%04d", calendar.get(Calendar.YEAR));
        String month = String.format(Locale.US, "%02d", calendar.get(Calendar.MONTH) + 1);
        String filename = String.format(
                Locale.US,
                "%04d-%02d-%02d.tsv",
                calendar.get(Calendar.YEAR),
                calendar.get(Calendar.MONTH) + 1,
                calendar.get(Calendar.DAY_OF_MONTH));
        Path targetPath = baseOutputDirectory.resolve(symbol).resolve(year).resolve(month).resolve(filename);
        return new ExportJob(instrument, dayStart, dayStart + DAY_MS, targetPath);
    }

    private synchronized void recordAsyncFailure(String message, Exception error) {
        if (asyncFailure != null) {
            return;
        }
        asyncFailureMessage = message;
        asyncFailure = error;
        stopping = true;
    }

    private synchronized void abortStrategy(String message, Exception error) {
        if (stopping && asyncFailure == null && error == null) {
            return;
        }
        stopping = true;
        cancelRetries();
        if (activeWriter != null) {
            activeWriter.abortQuietly();
            activeWriter = null;
        }
        err("[history-export] " + message);
        if (error != null) {
            err(error.toString());
        }
        if (context != null) {
            context.stop();
        }
    }

    private void printSummary() {
        print(String.format(
                Locale.US,
                "[history-export] summary queued_days=%d skipped_days=%d unavailable_years=%d unavailable_days=%d completed_days=%d completed_quotes=%d retry_attempts=%d",
                queuedDays,
                skippedDays,
                unavailableYears,
                unavailableDays,
                completedDays,
                completedQuotes,
                retryAttempts));
        for (Instrument instrument : exportedDaysByInstrument.keySet()) {
            print(String.format(
                    Locale.US,
                    "[history-export] instrument=%s exported_days=%d exported_quotes=%d",
                    instrument,
                    exportedDaysByInstrument.get(instrument),
                    exportedTicksByInstrument.get(instrument)));
        }
    }

    private Set<Instrument> subscribeAndFilterInstruments(Set<Instrument> requestedInstruments) {
        context.setSubscribedInstruments(requestedInstruments, true);

        LinkedHashSet<Instrument> subscribedInstruments = new LinkedHashSet<Instrument>(context.getSubscribedInstruments());
        subscribedInstruments.retainAll(requestedInstruments);

        LinkedHashSet<String> blockedCrypto = new LinkedHashSet<String>();
        LinkedHashSet<String> blockedOther = new LinkedHashSet<String>();
        for (Instrument instrument : requestedInstruments) {
            if (subscribedInstruments.contains(instrument)) {
                continue;
            }
            String symbol = instrument.toString();
            if (isCryptoInstrument(symbol)) {
                blockedCrypto.add(symbol);
            } else {
                blockedOther.add(symbol);
            }
        }

        if (!blockedCrypto.isEmpty()) {
            err("[history-export] cryptos non abonnees: " + blockedCrypto
                    + ". Accepter d'abord la \"Cryptocurrencies Disclaimer\" dans JForex puis relancer la strategie.");
        }
        if (!blockedOther.isEmpty()) {
            err("[history-export] instruments refuses ou indisponibles apres tentative d'abonnement: " + blockedOther);
        }
        if (subscribedInstruments.size() != requestedInstruments.size()) {
            throw new IllegalArgumentException("Tous les instruments demandes doivent etre abonnes");
        }
        return subscribedInstruments;
    }

    private Set<Instrument> parseInstruments(String csv) {
        LinkedHashSet<Instrument> instruments = new LinkedHashSet<Instrument>();
        LinkedHashSet<String> skippedInstruments = new LinkedHashSet<String>();
        for (String raw : csv.split(",")) {
            String token = raw.trim().toUpperCase(Locale.US);
            if (token.isEmpty()) {
                continue;
            }
            if (!token.contains("/") && token.length() != 6) {
                throw new IllegalArgumentException("Instrument invalide: " + raw);
            }
            String normalized = token.contains("/") ? token : token.substring(0, 3) + "/" + token.substring(3);
            if (normalized.length() < 7) {
                throw new IllegalArgumentException("Instrument invalide: " + raw);
            }
            Instrument instrument = Instrument.fromString(normalized);
            if (instrument == null) {
                skippedInstruments.add(normalized);
                continue;
            }
            instruments.add(instrument);
        }
        if (instruments.isEmpty()) {
            if (!skippedInstruments.isEmpty()) {
                throw new IllegalArgumentException("Aucun instrument supporte par JForex: " + skippedInstruments);
            }
            throw new IllegalArgumentException("Aucun instrument fourni");
        }
        if (!skippedInstruments.isEmpty()) {
            err("[history-export] instruments ignores car indisponibles ou inconnus dans ce JForex: " + skippedInstruments);
        }
        return instruments;
    }

    private static boolean isCryptoInstrument(String symbol) {
        return "BTC/USD".equals(symbol) || "ETH/USD".equals(symbol) || "XRP/USD".equals(symbol);
    }

    private static long parseUtcDate(String text) throws ParseException {
        if (text == null || !text.trim().matches("\\d{4}-\\d{2}-\\d{2}")) {
            throw new ParseException("Date attendue au format yyyy-MM-dd: " + text, 0);
        }
        SimpleDateFormat formatter = new SimpleDateFormat("yyyy-MM-dd", Locale.US);
        formatter.setLenient(false);
        formatter.setTimeZone(GMT);
        return formatter.parse(text.trim()).getTime();
    }

    private static long floorUtcDay(long timestampMs) {
        Calendar calendar = Calendar.getInstance(GMT);
        calendar.setTimeInMillis(timestampMs);
        calendar.set(Calendar.HOUR_OF_DAY, 0);
        calendar.set(Calendar.MINUTE, 0);
        calendar.set(Calendar.SECOND, 0);
        calendar.set(Calendar.MILLISECOND, 0);
        return calendar.getTimeInMillis();
    }

    private static long nextUtcYear(long timestampMs) {
        Calendar calendar = Calendar.getInstance(GMT);
        calendar.setTimeInMillis(timestampMs);
        int nextYear = calendar.get(Calendar.YEAR) + 1;
        calendar.clear();
        calendar.set(nextYear, Calendar.JANUARY, 1);
        return calendar.getTimeInMillis();
    }

    private static long computeEndExclusive(String configuredEndDate) throws ParseException {
        String trimmed = configuredEndDate == null ? "" : configuredEndDate.trim();
        if (trimmed.isEmpty()) {
            return floorUtcDay(System.currentTimeMillis());
        }
        return Math.min(parseUtcDate(trimmed) + DAY_MS, floorUtcDay(System.currentTimeMillis()));
    }

    private static String formatUtcDay(long timestampMs) {
        SimpleDateFormat formatter = new SimpleDateFormat("yyyy-MM-dd", Locale.US);
        formatter.setTimeZone(GMT);
        return formatter.format(new Date(timestampMs));
    }

    private static Path tempPath(Path finalPath) {
        return Paths.get(finalPath.toString() + ".part");
    }

    private static void moveReplacing(Path source, Path target) throws IOException {
        try {
            Files.move(source, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } catch (AtomicMoveNotSupportedException error) {
            Files.move(source, target, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    private static void validateQuote(long timestampMs, double bid, double ask,
                                      double bidSize, double askSize, long dayStartMs,
                                      long previousTimestampMs) throws IOException {
        if (timestampMs < dayStartMs || timestampMs >= dayStartMs + DAY_MS) {
            throw new InvalidTickException("Tick hors du jour UTC: " + timestampMs);
        }
        if (timestampMs < previousTimestampMs) {
            throw new InvalidTickException("Timestamps decroissants: " + previousTimestampMs + " -> " + timestampMs);
        }
        if (!Double.isFinite(bid) || !Double.isFinite(ask)
                || !Double.isFinite(bidSize) || !Double.isFinite(askSize)
                || bid <= 0 || ask < bid || bidSize < 0 || askSize < 0) {
            throw new InvalidTickException("Bid/ask/volumes invalides: " + bid + "/" + ask
                    + " volumes=" + bidSize + "/" + askSize);
        }
    }

    /** Verifie tout le fichier, y compris la derniere fin de ligne, avant publication ou reprise. */
    private static long validateDayFile(Path path, String symbol, long dayStartMs) throws IOException {
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            if (channel.size() == 0) {
                throw new IOException("Fichier vide: " + path);
            }
            channel.position(channel.size() - 1);
            ByteBuffer lastByte = ByteBuffer.allocate(1);
            if (channel.read(lastByte) != 1 || lastByte.get(0) != '\n') {
                throw new IOException("Derniere trame tronquee: " + path);
            }
        }
        long sequence = 0;
        long previousTimestampMs = dayStartMs;
        String fileSession = null;
        boolean sawStop = false;
        long lineNumber = 0;
        try (BufferedReader reader = Files.newBufferedReader(path, StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                lineNumber++;
                try {
                    String[] cells = line.split("\t", -1);
                    if (cells.length != 9 || !symbol.equals(cells[1]) || cells[3].isEmpty() || sawStop) {
                        throw new IOException("Trame incomplete, symbole/session incorrects ou trame apres STOP");
                    }
                    long timestampMs = Long.parseLong(cells[2]);
                    long frameSequence = Long.parseLong(cells[4]);
                    double bid = Double.parseDouble(cells[5]);
                    double ask = Double.parseDouble(cells[6]);
                    double bidSize = Double.parseDouble(cells[7]);
                    double askSize = Double.parseDouble(cells[8]);
                    if (fileSession == null) {
                        if (!"START".equals(cells[0]) || timestampMs != dayStartMs || frameSequence != 0) {
                            throw new IOException("START initial invalide ou absent");
                        }
                        fileSession = cells[3];
                    } else {
                        if (!fileSession.equals(cells[3])) {
                            throw new IOException("Session modifiee en cours de jour");
                        }
                        if ("QUOTE".equals(cells[0])) {
                            if (frameSequence != sequence + 1) {
                                throw new IOException("Sequence manquante ou dupliquee: " + frameSequence);
                            }
                            validateQuote(timestampMs, bid, ask, bidSize, askSize, dayStartMs, previousTimestampMs);
                            previousTimestampMs = timestampMs;
                            sequence = frameSequence;
                            continue;
                        }
                        if (!"STOP".equals(cells[0]) || timestampMs != dayStartMs + DAY_MS - 1
                                || frameSequence != sequence) {
                            throw new IOException("STOP invalide ou type de trame inattendu");
                        }
                        sawStop = true;
                    }
                    if (bid != 0 || ask != 0 || bidSize != 0 || askSize != 0) {
                        throw new IOException("Valeurs de controle START/STOP invalides");
                    }
                } catch (IOException | IllegalArgumentException error) {
                    throw new IOException(path + ":" + lineNumber + " : " + error.getMessage(), error);
                }
            }
        }
        if (fileSession == null || !sawStop) {
            throw new IOException("Jour incomplet, START/STOP manquants: " + path);
        }
        return sequence;
    }

    private void print(String message) {
        console.getOut().println(message);
    }

    private void err(String message) {
        console.getErr().println(message);
    }

    @Override
    public void onTick(Instrument instrument, ITick tick) throws JFException {}

    @Override
    public void onBar(Instrument instrument, Period period, IBar askBar, IBar bidBar) throws JFException {}

    @Override
    public void onMessage(IMessage message) throws JFException {}

    @Override
    public void onAccount(IAccount account) throws JFException {}

    @Override
    public synchronized void onStop() throws JFException {
        stopping = true;
        cancelRetries();
        if (activeWriter != null) {
            activeWriter.abortQuietly();
            activeWriter = null;
        }
        if (asyncFailure != null) {
            err("[history-export] stop apres erreur: " + asyncFailureMessage);
        }
        releaseExportLock();
    }

    private void releaseExportLock() {
        try {
            if (exportLock != null) {
                exportLock.release();
                exportLock = null;
            }
        } catch (IOException error) {
            err("[history-export] Liberation du verrou impossible: " + error);
        } finally {
            try {
                if (lockChannel != null) {
                    lockChannel.close();
                    lockChannel = null;
                }
            } catch (IOException error) {
                err("[history-export] Fermeture du verrou impossible: " + error);
            }
        }
    }

    private static final class InvalidTickException extends IOException {
        private InvalidTickException(String message) {
            super(message);
        }
    }

    private static final class ExportJob {
        private final Instrument instrument;
        private final long startInclusiveMs;
        private final long endExclusiveMs;
        private final Path targetPath;
        private long retries = 0;

        private ExportJob(Instrument instrument, long startInclusiveMs, long endExclusiveMs, Path targetPath) {
            this.instrument = instrument;
            this.startInclusiveMs = startInclusiveMs;
            this.endExclusiveMs = endExclusiveMs;
            this.targetPath = targetPath;
        }
    }

    private static final class DayWriter {
        private final Path finalPath;
        private final Path tempPath;
        private final String symbol;
        private final String session;
        private final BufferedWriter writer;
        private final long dayStartMs;
        private long previousTimestampMs;
        private long sequence = 0;
        private long quoteCount = 0;
        private boolean closed = false;
        private boolean failed = false;

        private DayWriter(Path finalPath, Instrument instrument, String session, long dayStartMs) throws IOException {
            this.finalPath = finalPath;
            this.tempPath = tempPath(finalPath);
            this.symbol = instrument.toString().replace("/", "");
            this.session = session;
            this.dayStartMs = dayStartMs;
            this.previousTimestampMs = dayStartMs;
            Files.createDirectories(finalPath.getParent());
            writer = Files.newBufferedWriter(
                    tempPath,
                    StandardCharsets.UTF_8,
                    StandardOpenOption.CREATE_NEW,
                    StandardOpenOption.WRITE);
            try {
                writeFrame("START", dayStartMs, 0.0, 0.0, 0.0, 0.0);
            } catch (IOException error) {
                abortQuietly();
                throw error;
            }
        }

        private synchronized void writeQuote(long timestampMs, double bid, double ask,
                                             double bidSize, double askSize) throws IOException {
            ensureWritable();
            try {
                validateQuote(timestampMs, bid, ask, bidSize, askSize, dayStartMs, previousTimestampMs);
                sequence++;
                writeFrame("QUOTE", timestampMs, bid, ask, bidSize, askSize);
                previousTimestampMs = timestampMs;
                quoteCount++;
            } catch (IOException error) {
                failed = true;
                throw error;
            }
        }

        private synchronized void finish(long stopTimestampMs) throws IOException {
            ensureWritable();
            if (stopTimestampMs != dayStartMs + DAY_MS - 1) {
                throw new IOException("Borne STOP incorrecte: " + stopTimestampMs);
            }
            writeFrame("STOP", stopTimestampMs, 0.0, 0.0, 0.0, 0.0);
            writer.close();
            closed = true;
            if (validateDayFile(tempPath, symbol, dayStartMs) != quoteCount) {
                throw new IOException("Nombre de trames relues different du nombre ecrit");
            }
            moveReplacing(tempPath, finalPath);
        }

        private synchronized void abortQuietly() {
            failed = true;
            if (!closed) {
                try {
                    writer.close();
                } catch (IOException ignored) {
                    // Best effort only.
                }
                closed = true;
            }
            try {
                Files.deleteIfExists(tempPath);
            } catch (IOException ignored) {
                // Best effort only.
            }
        }

        private synchronized long getQuoteCount() {
            return quoteCount;
        }

        private void ensureWritable() throws IOException {
            if (closed || failed) {
                throw new IOException("Jour ferme ou invalide, publication interdite");
            }
        }

        private void writeFrame(String type, long timestampMs, double bid, double ask,
                                double bidSize, double askSize) throws IOException {
            writer.write(type + "\t" + symbol + "\t" + timestampMs + "\t" + session + "\t"
                    + sequence + "\t" + bid + "\t" + ask + "\t" + bidSize + "\t" + askSize + "\n");
        }
    }
}
