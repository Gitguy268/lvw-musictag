"""Tag vocabulary: the 56 MTG-Jamendo mood/theme tags (names only, as facts) plus FMA's 16 top-level genres.

Mood/theme captions were written once, before any score was seen, following the CLAP2 card's advice
(several full sentences per class, no bare labels, no negations). `clap.py prompts validation` then picks,
per tag, one of 9 caption sets by ROC-AUC on the MTG-Jamendo validation split (data/prompts.json). That
choice is the only use of MTG labels outside the test score (owner's decision, 2026-12-16); no MTG audio
or labels are trained on, and the test split is scored once.
"""
MOODS = ['action', 'adventure', 'advertising', 'background', 'ballad', 'calm', 'children', 'christmas', 'commercial',
         'cool', 'corporate', 'dark', 'deep', 'documentary', 'drama', 'dramatic', 'dream', 'emotional', 'energetic',
         'epic', 'fast', 'film', 'fun', 'funny', 'game', 'groovy', 'happy', 'heavy', 'holiday', 'hopeful', 'inspiring',
         'love', 'meditative', 'melancholic', 'melodic', 'motivational', 'movie', 'nature', 'party', 'positive',
         'powerful', 'relaxing', 'retro', 'romantic', 'sad', 'sexy', 'slow', 'soft', 'soundscape', 'space', 'sport', 'summer',
         'trailer', 'travel', 'upbeat', 'uplifting']
assert len(MOODS) == 56

GENRES = ['Blues', 'Classical', 'Country', 'Easy Listening', 'Electronic', 'Experimental', 'Folk', 'Hip-Hop',
          'Instrumental', 'International', 'Jazz', 'Old-Time / Historic', 'Pop', 'Rock', 'Soul-RnB', 'Spoken']

CAPTIONS = {
    'action': ['Intense, driving music for an action scene.', 'A fast, tense track for a chase or a fight.', 'Action movie music with pounding drums.'],
    'adventure': ['Adventurous orchestral music for a journey.', 'A bold, sweeping track that feels like an adventure.', 'Music for an exciting quest.'],
    'advertising': ['Catchy music for a TV commercial.', 'A short, bright jingle-like track for an advert.', 'Upbeat background music for an advertisement.'],
    'background': ['Unobtrusive background music.', 'Simple, quiet music that stays in the background.', 'Light music meant to play behind a video.'],
    'ballad': ['A slow, emotional ballad.', 'A gentle love ballad with a singer.', 'A soft ballad with piano and vocals.'],
    'calm': ['Calm, peaceful music.', 'A quiet, gentle and calm piece.', 'Soothing music with a slow, calm feel.'],
    'children': ['Playful music for children.', 'A cheerful song for kids.', 'Simple, bouncy music for a children\'s show.'],
    'christmas': ['Christmas music with sleigh bells.', 'A festive Christmas song.', 'Holiday music for Christmas time.'],
    'commercial': ['Polished, upbeat music for a commercial.', 'Bright music made for a product video.', 'Positive commercial music with a steady beat.'],
    'cool': ['Cool, laid-back music.', 'A stylish, relaxed and cool groove.', 'Smooth music with a cool vibe.'],
    'corporate': ['Corporate background music for a business presentation.', 'Light, optimistic corporate music with piano and guitar.', 'Motivational music for a company video.'],
    'dark': ['Dark, ominous music.', 'A gloomy, menacing track.', 'Brooding music with a dark atmosphere.'],
    'deep': ['Deep, immersive music.', 'A deep and atmospheric track with a heavy bass.', 'Hypnotic, deep electronic music.'],
    'documentary': ['Music for a documentary film.', 'Thoughtful background music for a documentary.', 'A calm, informative-sounding documentary score.'],
    'drama': ['Music for a dramatic scene in a TV drama.', 'Emotional drama underscore.', 'A tense, serious piece for a drama.'],
    'dramatic': ['Dramatic music with big dynamics.', 'A very dramatic orchestral track.', 'Intense, dramatic music building up.'],
    'dream': ['Dreamy, floating music.', 'A soft, dreamlike track with reverb.', 'Ethereal music that sounds like a dream.'],
    'emotional': ['Emotional, moving music.', 'A heartfelt and emotional piece.', 'Touching music full of emotion.'],
    'energetic': ['Energetic, lively music.', 'A high-energy track with a strong beat.', 'Powerful, energetic music that makes you move.'],
    'epic': ['Epic orchestral music with choir.', 'A huge, epic cinematic track.', 'Grand, epic music for a battle.'],
    'fast': ['Fast music with a quick tempo.', 'A very fast, rapid track.', 'Quick, hurried music.'],
    'film': ['Music from a film soundtrack.', 'A cinematic film score.', 'Orchestral music for a movie scene.'],
    'fun': ['Fun, playful music.', 'A cheerful, fun track.', 'Lighthearted music that is fun to listen to.'],
    'funny': ['Funny, comical music.', 'A silly, humorous track.', 'Quirky music for a comedy scene.'],
    'game': ['Video game music.', 'A looping soundtrack for a video game.', 'Chiptune-style music for a game.'],
    'groovy': ['Groovy music with a funky bass line.', 'A funky, groovy track.', 'Music with a strong groove you can dance to.'],
    'happy': ['Happy, cheerful music.', 'A joyful song with a bright mood.', 'This music sounds happy and carefree.'],
    'heavy': ['Heavy music with distorted guitars.', 'A heavy, loud and aggressive track.', 'Heavy rock with pounding drums.'],
    'holiday': ['Holiday music for a vacation.', 'Relaxed, sunny holiday music.', 'Festive music for the holidays.'],
    'hopeful': ['Hopeful, optimistic music.', 'A track that sounds full of hope.', 'Gentle music with a hopeful feeling.'],
    'inspiring': ['Inspiring, uplifting music.', 'An inspirational track that builds up.', 'Music that sounds inspiring and motivating.'],
    'love': ['A love song.', 'Romantic music about love.', 'Tender music about being in love.'],
    'meditative': ['Meditative ambient music.', 'Slow music for meditation.', 'A calm drone for meditation and yoga.'],
    'melancholic': ['Melancholic music.', 'A wistful, melancholic piece.', 'Sad and nostalgic music.'],
    'melodic': ['Melodic music with a clear melody.', 'A very melodic track.', 'Music built around a beautiful melody.'],
    'motivational': ['Motivational music.', 'A motivating track for a workout or a speech.', 'Driving music that sounds motivational.'],
    'movie': ['Music for a movie.', 'A movie soundtrack piece.', 'Cinematic music from a movie.'],
    'nature': ['Music inspired by nature.', 'Peaceful music with sounds of nature.', 'Organic, natural-sounding music.'],
    'party': ['Party music for dancing.', 'A club track for a party.', 'Upbeat dance music for a party.'],
    'positive': ['Positive, optimistic music.', 'A bright, positive track.', 'Feel-good music with a positive mood.'],
    'powerful': ['Powerful, strong music.', 'A powerful track with big drums.', 'Forceful music full of power.'],
    'relaxing': ['Relaxing, chilled-out music.', 'A slow, relaxing track to unwind to.', 'Easy, relaxing music for a lazy afternoon.'],
    'retro': ['Retro music with a vintage sound.', 'A retro 80s-style track.', 'Old-school music with a retro feel.'],
    'romantic': ['Romantic music.', 'A tender, romantic piece.', 'Soft romantic music for a couple.'],
    'sad': ['Sad music.', 'A sorrowful, sad piece.', 'Slow music that sounds sad.'],
    'sexy': ['Sexy, sensual music.', 'A smooth, seductive track.', 'Sultry music with a sensual groove.'],
    'slow': ['Slow music.', 'A slow track with a relaxed tempo.', 'Music played at a slow pace.'],
    'soft': ['Soft, gentle music.', 'A quiet, soft piece.', 'Delicate music played softly.'],
    'soundscape': ['An ambient soundscape.', 'Atmospheric sound design and textures.', 'A drifting soundscape with no clear beat.'],
    'space': ['Spacey music about outer space.', 'Cosmic ambient music with synthesizers.', 'Music that sounds like floating in space.'],
    'sport': ['Music for a sports video.', 'An energetic sports anthem.', 'Pumping music for sport highlights.'],
    'summer': ['Summer music.', 'A sunny summer track.', 'Bright music for a summer day.'],
    'trailer': ['Music for a movie trailer.', 'A trailer track with big hits and rises.', 'Epic trailer music building to a climax.'],
    'travel': ['Music for a travel video.', 'Light music for a journey or a road trip.', 'Easygoing travel music.'],
    'upbeat': ['Upbeat music.', 'A lively, upbeat track.', 'Bouncy music with an upbeat tempo.'],
    'uplifting': ['Uplifting music.', 'A track that lifts the mood.', 'Euphoric, uplifting music.'],
}
assert set(CAPTIONS) == set(MOODS)
